// Clean-room C++17 multi-threaded BPE tokenizer and sequence packing engine for Halo.
// Compiles standalone with: g++ -O3 -std=c++17 -pthread -shared -fPIC -Wall -Wextra

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <queue>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace {

// ---------------------------------------------------------------------------
// Fast 64-bit string hash & power-of-2 utils
// ---------------------------------------------------------------------------

inline uint64_t hash_bytes(const uint8_t* data, size_t len) noexcept {
    uint64_t h = 0xcbf29ce484222325ULL ^ (len * 0x9e3779b97f4a7c15ULL);
    size_t i = 0;
    while (i + 8 <= len) {
        uint64_t v;
        std::memcpy(&v, data + i, 8);
        h ^= v;
        h *= 0x100000001b3ULL;
        i += 8;
    }
    while (i < len) {
        h ^= data[i++];
        h *= 0x100000001b3ULL;
    }
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdULL;
    h ^= h >> 33;
    h *= 0xc4ceb9fe1a85ec53ULL;
    h ^= h >> 33;
    return h ? h : 1ULL;
}

inline uint64_t hash_u64(uint64_t x) noexcept {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ULL;
    x ^= x >> 33;
    return x;
}

inline size_t next_pow2(size_t n) noexcept {
    size_t p = 1;
    while (p < n) p <<= 1;
    return p;
}

// ---------------------------------------------------------------------------
// Global BMP Unicode category table (populated once from Python unicodedata)
// ---------------------------------------------------------------------------
// Low 4 bits = category:
//   0 = OTHER (punct/symbol/control, not L/M/N/S)
//   1 = L_ONLY (Ll)
//   2 = U_ONLY (Lu, Lt)
//   3 = BOTH_LM_L (Lm, Lo)        -- in \p{L}, in O200K upper & lower groups
//   4 = BOTH_M (Mn, Mc, Me)       -- NOT in \p{L}, in O200K upper & lower groups
//   5 = NUM (Nd, Nl, No)
//   6 = WS (White_Space: Zs, Zl, Zp, U+0085, ASCII \s)
//   7 = FALLBACK (unassigned Cn, surrogates, invalid UTF-8, or cp >= 0x10000)
// Bit 4 (0x10): UC_NFC_MAYBE (codepoint may change under NFC normalization)

enum UniCat : uint8_t {
    UC_OTHER = 0,
    UC_LL = 1,
    UC_UU = 2,
    UC_LM_LO = 3,
    UC_MARK = 4,
    UC_NUM = 5,
    UC_WS = 6,
    UC_FALLBACK = 7,
    UC_CAT_MASK = 0x0F,
    UC_NFC_MAYBE = 0x10,
};

uint8_t g_bmp_cat[65536];
bool g_bmp_initialized = false;

inline uint8_t bmp_entry(int32_t cp) noexcept {
    if (cp < 0 || cp >= 65536) return UC_FALLBACK;
    return g_bmp_cat[cp];
}

// ---------------------------------------------------------------------------
// Flat open-addressing Bytes -> int32_t table (zero per-key heap allocations)
// ---------------------------------------------------------------------------

struct BytesIdMap {
    struct Slot {
        uint64_t hash = 0;
        uint32_t off = 0;
        uint32_t len = 0;
        int32_t val = -1;
    };

    std::vector<Slot> slots;
    std::vector<uint8_t> arena;
    size_t mask = 0;
    size_t count = 0;

    void init(size_t expected_entries, size_t expected_bytes) {
        size_t cap = next_pow2(std::max<size_t>(64, expected_entries * 2));
        slots.assign(cap, Slot{});
        arena.clear();
        arena.reserve(expected_bytes);
        mask = cap - 1;
        count = 0;
    }

    void rehash(size_t new_cap) {
        std::vector<Slot> old = std::move(slots);
        slots.assign(new_cap, Slot{});
        mask = new_cap - 1;
        for (const auto& s : old) {
            if (s.hash == 0) continue;
            size_t idx = s.hash & mask;
            while (slots[idx].hash != 0) idx = (idx + 1) & mask;
            slots[idx] = s;
        }
    }

    bool insert_if_absent(const uint8_t* data, size_t len, int32_t val) {
        if ((count + 1) * 10 >= slots.size() * 7) {
            rehash(slots.size() ? slots.size() * 2 : 64);
        }
        uint64_t h = hash_bytes(data, len);
        size_t idx = h & mask;
        while (slots[idx].hash != 0) {
            const Slot& s = slots[idx];
            if (s.hash == h && s.len == len && std::memcmp(arena.data() + s.off, data, len) == 0) {
                return false;
            }
            idx = (idx + 1) & mask;
        }
        uint32_t off = static_cast<uint32_t>(arena.size());
        arena.insert(arena.end(), data, data + len);
        slots[idx] = Slot{h, off, static_cast<uint32_t>(len), val};
        ++count;
        return true;
    }

    inline int32_t find_with_hash(const uint8_t* data, size_t len, uint64_t h) const noexcept {
        if (slots.empty()) return -1;
        size_t idx = h & mask;
        while (true) {
            const Slot& s = slots[idx];
            if (s.hash == 0) return -1;
            if (s.hash == h && s.len == len && std::memcmp(arena.data() + s.off, data, len) == 0) {
                return s.val;
            }
            idx = (idx + 1) & mask;
        }
    }

    inline int32_t find(const uint8_t* data, size_t len) const noexcept {
        return find_with_hash(data, len, hash_bytes(data, len));
    }
};

// ---------------------------------------------------------------------------
// Flat open-addressing Merge Table: (left_id, right_id) -> (rank, merged_id)
// ---------------------------------------------------------------------------

struct MergeTable {
    static constexpr uint64_t EMPTY_KEY = std::numeric_limits<uint64_t>::max();
    struct Slot {
        uint64_t key = EMPTY_KEY;
        uint32_t rank = std::numeric_limits<uint32_t>::max();
        int32_t merged_id = -1;
    };

    std::vector<Slot> slots;
    size_t mask = 0;

    void init(size_t expected_entries) {
        size_t cap = next_pow2(std::max<size_t>(64, expected_entries * 2));
        slots.assign(cap, Slot{});
        mask = cap - 1;
    }

    inline void insert_if_absent(int32_t left, int32_t right, uint32_t rank, int32_t merged_id) noexcept {
        uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(left)) << 32) |
                       static_cast<uint32_t>(right);
        size_t idx = hash_u64(key) & mask;
        while (slots[idx].key != EMPTY_KEY) {
            if (slots[idx].key == key) return;
            idx = (idx + 1) & mask;
        }
        slots[idx] = Slot{key, rank, merged_id};
    }

    inline bool find(int32_t left, int32_t right, uint32_t& out_rank, int32_t& out_merged) const noexcept {
        if (slots.empty()) return false;
        uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(left)) << 32) |
                       static_cast<uint32_t>(right);
        size_t idx = hash_u64(key) & mask;
        while (true) {
            const Slot& s = slots[idx];
            if (s.key == EMPTY_KEY) return false;
            if (s.key == key) {
                out_rank = s.rank;
                out_merged = s.merged_id;
                return true;
            }
            idx = (idx + 1) & mask;
        }
    }
};

// ---------------------------------------------------------------------------
// Direct-mapped 256 KB L2-resident inline cache for short 1-token pieces (len <= 7)
// ---------------------------------------------------------------------------

struct FastShortCache {
    static constexpr size_t BITS = 14;  // 16,384 slots * 16 bytes = 256 KB (L2 resident)
    static constexpr size_t SIZE = 1ULL << BITS;
    static constexpr size_t SHIFT = 64 - BITS;

    struct Entry {
        uint64_t key = 0;  // bijective: (len << 56) | raw_bytes[0..len-1], always != 0 for len in 1..7
        int32_t id = -1;
        int32_t pad = 0;
    };

    std::vector<Entry> slots;

    void init() { slots.assign(SIZE, Entry{}); }

    static inline uint64_t pack_key(const uint8_t* ptr, size_t len) noexcept {
        uint64_t v = 0;
        // Branchless/unrolled small copy for len in [1, 7]
        switch (len) {
            case 7: v |= static_cast<uint64_t>(ptr[6]) << 48; [[fallthrough]];
            case 6: v |= static_cast<uint64_t>(ptr[5]) << 40; [[fallthrough]];
            case 5: v |= static_cast<uint64_t>(ptr[4]) << 32; [[fallthrough]];
            case 4: {
                uint32_t w;
                std::memcpy(&w, ptr, 4);
                v |= w;
                break;
            }
            case 3: v |= static_cast<uint64_t>(ptr[2]) << 16; [[fallthrough]];
            case 2: {
                uint16_t h;
                std::memcpy(&h, ptr, 2);
                v |= h;
                break;
            }
            case 1: v = ptr[0]; break;
            default: break;
        }
        return v | (static_cast<uint64_t>(len) << 56);
    }

    inline bool lookup_and_emit(uint64_t pk, std::vector<int32_t>& out) const {
        const Entry& e = slots[(pk * 0x9e3779b97f4a7c15ULL) >> SHIFT];
        if (e.key == pk) {
            out.push_back(e.id);
            return true;
        }
        return false;
    }

    inline void store(uint64_t pk, int32_t id) noexcept {
        Entry& e = slots[(pk * 0x9e3779b97f4a7c15ULL) >> SHIFT];
        e.key = pk;
        e.id = id;
    }
};

// ---------------------------------------------------------------------------
// Thread-local flat piece cache: raw bytes -> 1 inline token or arena span
// ---------------------------------------------------------------------------

struct PieceCache {
    struct Slot {
        uint64_t hash = 0;
        uint32_t key_off = 0;
        uint32_t key_len = 0;
        uint32_t val_off = 0;  // If val_len == 1, stores token_id directly.
        uint32_t val_len = 0;
    };

    std::vector<Slot> slots;
    std::vector<uint8_t> key_arena;
    std::vector<int32_t> val_arena;
    size_t mask = 0;
    size_t count = 0;
    static constexpr size_t MAX_SLOTS = 1 << 20;

    void init(size_t initial_cap = 131072) {
        size_t cap = next_pow2(initial_cap);
        slots.assign(cap, Slot{});
        key_arena.clear();
        key_arena.reserve(1 << 20);
        val_arena.clear();
        val_arena.reserve(1 << 17);
        mask = cap - 1;
        count = 0;
    }

    void rehash(size_t new_cap) {
        std::vector<Slot> old = std::move(slots);
        slots.assign(new_cap, Slot{});
        mask = new_cap - 1;
        for (const auto& s : old) {
            if (s.hash == 0) continue;
            size_t idx = s.hash & mask;
            while (slots[idx].hash != 0) idx = (idx + 1) & mask;
            slots[idx] = s;
        }
    }

    inline bool lookup_and_emit(
        const uint8_t* data, size_t len, uint64_t h, std::vector<int32_t>& out
    ) const {
        size_t idx = h & mask;
        while (true) {
            const Slot& s = slots[idx];
            if (s.hash == 0) return false;
            if (s.hash == h && s.key_len == len && std::memcmp(key_arena.data() + s.key_off, data, len) == 0) {
                if (s.val_len == 1) {
                    out.push_back(static_cast<int32_t>(s.val_off));
                } else if (s.val_len > 1) {
                    const int32_t* p = val_arena.data() + s.val_off;
                    out.insert(out.end(), p, p + s.val_len);
                }
                return true;
            }
            idx = (idx + 1) & mask;
        }
    }

    void insert(const uint8_t* data, size_t len, uint64_t h, const int32_t* ids, size_t n_ids) {
        if (len > 128) return;
        if ((count + 1) * 10 >= slots.size() * 7) {
            if (slots.size() >= MAX_SLOTS) return;
            rehash(slots.size() * 2);
        }
        size_t idx = h & mask;
        while (slots[idx].hash != 0) {
            const Slot& s = slots[idx];
            if (s.hash == h && s.key_len == len && std::memcmp(key_arena.data() + s.key_off, data, len) == 0) {
                return;
            }
            idx = (idx + 1) & mask;
        }
        uint32_t koff = static_cast<uint32_t>(key_arena.size());
        key_arena.insert(key_arena.end(), data, data + len);
        uint32_t voff = 0;
        if (n_ids == 1) {
            voff = static_cast<uint32_t>(ids[0]);
        } else if (n_ids > 1) {
            voff = static_cast<uint32_t>(val_arena.size());
            val_arena.insert(val_arena.end(), ids, ids + n_ids);
        }
        slots[idx] = Slot{h, koff, static_cast<uint32_t>(len), voff, static_cast<uint32_t>(n_ids)};
        ++count;
    }
};

// ---------------------------------------------------------------------------
// Fast 2-byte L1 prefix bitset + bucketed exact matcher for added/guard tokens
// ---------------------------------------------------------------------------

struct GuardMatcher {
    bool enabled = false;
    uint8_t first_mask[256] = {};
    uint8_t single_mask[256] = {};
    uint64_t pair_bits[1024] = {};  // 65536 bits = 8 KB (L1 resident)
    int n_swar_bytes = 0;           // 1..3 when SWAR fast scan applies, else 0
    uint64_t swar_masks[3] = {};
    struct Entry {
        uint32_t off;
        uint32_t len;
    };
    std::vector<uint8_t> arena;
    std::array<std::vector<Entry>, 256> buckets;

    void clear() {
        enabled = false;
        n_swar_bytes = 0;
        std::memset(first_mask, 0, sizeof(first_mask));
        std::memset(single_mask, 0, sizeof(single_mask));
        std::memset(pair_bits, 0, sizeof(pair_bits));
        arena.clear();
        for (auto& b : buckets) b.clear();
    }

    void add(const uint8_t* data, size_t len) {
        if (len == 0) return;
        enabled = true;
        uint8_t b0 = data[0];
        first_mask[b0] = 1;
        if (len == 1) {
            single_mask[b0] = 1;
            return;
        }
        uint16_t pair = (static_cast<uint16_t>(b0) << 8) | data[1];
        pair_bits[pair >> 6] |= (1ULL << (pair & 63));
        uint32_t off = static_cast<uint32_t>(arena.size());
        arena.insert(arena.end(), data, data + len);
        buckets[b0].push_back(Entry{off, static_cast<uint32_t>(len)});
    }

    void finalize() {
        int distinct = 0;
        uint8_t bytes[4] = {};
        for (int b = 0; b < 256; ++b) {
            if (first_mask[b]) {
                if (distinct < 3) bytes[distinct] = static_cast<uint8_t>(b);
                ++distinct;
            }
        }
        if (distinct >= 1 && distinct <= 3) {
            n_swar_bytes = distinct;
            for (int k = 0; k < distinct; ++k) {
                swar_masks[k] = 0x0101010101010101ULL * bytes[k];
            }
        } else {
            n_swar_bytes = 0;
        }
        for (auto& b : buckets) {
            std::sort(b.begin(), b.end(), [&](const Entry& a, const Entry& c) {
                uint8_t a1 = arena[a.off + 1];
                uint8_t c1 = arena[c.off + 1];
                if (a1 != c1) return a1 < c1;
                return a.len < c.len;
            });
        }
    }

    static inline uint64_t swar_has_zero(uint64_t x) noexcept {
        return (x - 0x0101010101010101ULL) & ~x & 0x8080808080808080ULL;
    }

    inline bool match_at(const uint8_t* data, size_t len, size_t i) const noexcept {
        uint8_t b0 = data[i];
        if (!first_mask[b0]) return false;
        if (single_mask[b0]) return true;
        if (i + 1 >= len) return false;
        uint8_t b1 = data[i + 1];
        uint16_t pair = (static_cast<uint16_t>(b0) << 8) | b1;
        if ((pair_bits[pair >> 6] & (1ULL << (pair & 63))) == 0) return false;
        size_t rem = len - i;
        const auto& bucket = buckets[b0];
        size_t lo = 0, hi = bucket.size();
        while (lo < hi) {
            size_t mid = (lo + hi) >> 1;
            if (arena[bucket[mid].off + 1] < b1) lo = mid + 1;
            else hi = mid;
        }
        for (size_t k = lo; k < bucket.size(); ++k) {
            const Entry& e = bucket[k];
            if (arena[e.off + 1] != b1) break;
            if (e.len <= rem && std::memcmp(arena.data() + e.off + 2, data + i + 2, e.len - 2) == 0) {
                return true;
            }
        }
        return false;
    }

    // Fused single pass over [data, data+len): checks guard tokens AND whether all bytes are ASCII.
    inline void scan_guard_and_ascii(const uint8_t* data, size_t len, bool& out_guard_hit, bool& out_is_ascii) const noexcept {
        out_guard_hit = false;
        uint64_t high_acc = 0;
        if (!enabled) {
            size_t i = 0;
            while (i + 8 <= len) {
                uint64_t w;
                std::memcpy(&w, data + i, 8);
                high_acc |= w;
                i += 8;
            }
            uint8_t tail = 0;
            while (i < len) tail |= data[i++];
            out_is_ascii = ((high_acc & 0x8080808080808080ULL) == 0) && ((tail & 0x80) == 0);
            return;
        }
        if (n_swar_bytes > 0) {
            size_t i = 0;
            uint64_t m0 = swar_masks[0];
            uint64_t m1 = swar_masks[1];
            uint64_t m2 = swar_masks[2];
            if (n_swar_bytes == 1) {
                while (i + 8 <= len) {
                    uint64_t w;
                    std::memcpy(&w, data + i, 8);
                    high_acc |= w;
                    if (swar_has_zero(w ^ m0)) {
                        for (size_t k = 0; k < 8; ++k) {
                            if (match_at(data, len, i + k)) {
                                out_guard_hit = true;
                                out_is_ascii = false;
                                return;
                            }
                        }
                    }
                    i += 8;
                }
            } else if (n_swar_bytes == 2) {
                while (i + 8 <= len) {
                    uint64_t w;
                    std::memcpy(&w, data + i, 8);
                    high_acc |= w;
                    if (swar_has_zero(w ^ m0) | swar_has_zero(w ^ m1)) {
                        for (size_t k = 0; k < 8; ++k) {
                            if (match_at(data, len, i + k)) {
                                out_guard_hit = true;
                                out_is_ascii = false;
                                return;
                            }
                        }
                    }
                    i += 8;
                }
            } else {
                while (i + 8 <= len) {
                    uint64_t w;
                    std::memcpy(&w, data + i, 8);
                    high_acc |= w;
                    if (swar_has_zero(w ^ m0) | swar_has_zero(w ^ m1) | swar_has_zero(w ^ m2)) {
                        for (size_t k = 0; k < 8; ++k) {
                            if (match_at(data, len, i + k)) {
                                out_guard_hit = true;
                                out_is_ascii = false;
                                return;
                            }
                        }
                    }
                    i += 8;
                }
            }
            uint8_t tail = 0;
            while (i < len) {
                tail |= data[i];
                if (match_at(data, len, i)) {
                    out_guard_hit = true;
                    out_is_ascii = false;
                    return;
                }
                ++i;
            }
            out_is_ascii = ((high_acc & 0x8080808080808080ULL) == 0) && ((tail & 0x80) == 0);
            return;
        }
        uint8_t high_or = 0;
        for (size_t i = 0; i < len; ++i) {
            high_or |= data[i];
            if (match_at(data, len, i)) {
                out_guard_hit = true;
                out_is_ascii = false;
                return;
            }
        }
        out_is_ascii = (high_or & 0x80) == 0;
    }
};

// ---------------------------------------------------------------------------
// GPT-2 ByteLevel unicode<->byte table & UTF-8 codec
// ---------------------------------------------------------------------------

struct ByteLevelTables {
    int16_t unicode_to_byte[512];

    ByteLevelTables() {
        for (int i = 0; i < 512; ++i) unicode_to_byte[i] = -1;
        bool direct[256] = {};
        for (int b = 33; b <= 126; ++b) direct[b] = true;
        for (int b = 161; b <= 172; ++b) direct[b] = true;
        for (int b = 174; b <= 255; ++b) direct[b] = true;
        int extra = 256;
        for (int b = 0; b < 256; ++b) {
            int cp = direct[b] ? b : extra++;
            unicode_to_byte[cp] = static_cast<int16_t>(b);
        }
    }
};

const ByteLevelTables& byte_level_tables() {
    static const ByteLevelTables t;
    return t;
}

inline int32_t decode_utf8_cp(const uint8_t*& p, const uint8_t* end) noexcept {
    uint8_t c0 = *p;
    if (c0 < 0x80) {
        ++p;
        return c0;
    }
    if ((c0 & 0xE0) == 0xC0) {
        if (p + 2 > end) return -1;
        uint8_t c1 = p[1];
        if ((c1 & 0xC0) != 0x80) return -1;
        int32_t cp = ((c0 & 0x1F) << 6) | (c1 & 0x3F);
        p += 2;
        return cp;
    }
    if ((c0 & 0xF0) == 0xE0) {
        if (p + 3 > end) return -1;
        uint8_t c1 = p[1], c2 = p[2];
        if ((c1 & 0xC0) != 0x80 || (c2 & 0xC0) != 0x80) return -1;
        int32_t cp = ((c0 & 0x0F) << 12) | ((c1 & 0x3F) << 6) | (c2 & 0x3F);
        p += 3;
        return cp;
    }
    if ((c0 & 0xF8) == 0xF0) {
        if (p + 4 > end) return -1;
        uint8_t c1 = p[1], c2 = p[2], c3 = p[3];
        if ((c1 & 0xC0) != 0x80 || (c2 & 0xC0) != 0x80 || (c3 & 0xC0) != 0x80) return -1;
        int32_t cp = ((c0 & 0x07) << 18) | ((c1 & 0x3F) << 12) | ((c2 & 0x3F) << 6) | (c3 & 0x3F);
        p += 4;
        return cp;
    }
    return -1;
}

inline void encode_utf8_cp(uint32_t cp, std::string& out) {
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

// ---------------------------------------------------------------------------
// Fast RFC-8259 JSON cursor for tokenizer.json ("model"."vocab" & "merges")
// ---------------------------------------------------------------------------

struct JsonCursor {
    const uint8_t* p;
    const uint8_t* end;

    inline void skip_ws() noexcept {
        while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) ++p;
    }

    static inline int hex_val(uint8_t c) noexcept {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        return -1;
    }

    bool parse_hex4(uint32_t& out) noexcept {
        if (p + 4 > end) return false;
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            int h = hex_val(p[i]);
            if (h < 0) return false;
            v = (v << 4) | static_cast<uint32_t>(h);
        }
        p += 4;
        out = v;
        return true;
    }

    bool parse_string(std::string& out) {
        out.clear();
        if (p >= end || *p != '"') return false;
        ++p;
        const uint8_t* chunk_start = p;
        while (p < end) {
            uint8_t c = *p;
            if (c == '"') {
                out.append(reinterpret_cast<const char*>(chunk_start), static_cast<size_t>(p - chunk_start));
                ++p;
                return true;
            }
            if (c == '\\') {
                out.append(reinterpret_cast<const char*>(chunk_start), static_cast<size_t>(p - chunk_start));
                ++p;
                if (p >= end) return false;
                uint8_t e = *p++;
                switch (e) {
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
                            if (p + 2 <= end && p[0] == '\\' && p[1] == 'u') {
                                p += 2;
                                uint32_t low = 0;
                                if (!parse_hex4(low)) return false;
                                if (low >= 0xDC00 && low <= 0xDFFF) {
                                    cp = 0x10000 + (((cp - 0xD800) << 10) | (low - 0xDC00));
                                }
                            }
                        }
                        encode_utf8_cp(cp, out);
                        break;
                    }
                    default:
                        return false;
                }
                chunk_start = p;
            } else {
                ++p;
            }
        }
        return false;
    }

    bool skip_string() noexcept {
        if (p >= end || *p != '"') return false;
        ++p;
        while (p < end) {
            uint8_t c = *p++;
            if (c == '"') return true;
            if (c == '\\') {
                if (p >= end) return false;
                ++p;
            }
        }
        return false;
    }

    bool parse_int32(int32_t& out) noexcept {
        skip_ws();
        if (p >= end) return false;
        bool neg = false;
        if (*p == '-') {
            neg = true;
            ++p;
        }
        if (p >= end || *p < '0' || *p > '9') return false;
        int64_t v = 0;
        while (p < end && *p >= '0' && *p <= '9') {
            v = v * 10 + (*p - '0');
            ++p;
        }
        out = static_cast<int32_t>(neg ? -v : v);
        return true;
    }

    bool skip_value() noexcept {
        skip_ws();
        if (p >= end) return false;
        uint8_t c = *p;
        if (c == '"') return skip_string();
        if (c == '{' || c == '[') {
            uint8_t open_c = c;
            uint8_t close_c = (c == '{') ? '}' : ']';
            int depth = 1;
            ++p;
            while (p < end && depth > 0) {
                uint8_t ch = *p;
                if (ch == '"') {
                    if (!skip_string()) return false;
                } else {
                    if (ch == open_c) ++depth;
                    else if (ch == close_c) --depth;
                    ++p;
                }
            }
            return depth == 0;
        }
        while (p < end && *p != ',' && *p != '}' && *p != ']' && *p != ' ' && *p != '\t' && *p != '\n' && *p != '\r') {
            ++p;
        }
        return true;
    }
};

// ---------------------------------------------------------------------------
// Pre-tokenizer scanner modes (ASCII fast path + full BMP Unicode DFA)
// ---------------------------------------------------------------------------

enum PreTokMode : int32_t {
    PRETOK_O200K = 1,
    PRETOK_TEKKEN = 2,
    PRETOK_QWEN2 = 3,
    PRETOK_CL100K = 4,
    PRETOK_SPACE_NL = 5,
    PRETOK_SPACE_NL_ASCII = 6,
};

enum AsciiClass : uint8_t {
    AC_OTHER = 0,
    AC_LOWER = 1,
    AC_UPPER = 2,
    AC_DIGIT = 4,
    AC_SPACE = 8,
    AC_CRLF = 16,
};

struct AsciiTable {
    uint8_t cls[256];
    AsciiTable() {
        std::memset(cls, 0, sizeof(cls));
        for (int c = 'a'; c <= 'z'; ++c) cls[c] = AC_LOWER;
        for (int c = 'A'; c <= 'Z'; ++c) cls[c] = AC_UPPER;
        for (int c = '0'; c <= '9'; ++c) cls[c] = AC_DIGIT;
        cls[static_cast<uint8_t>(' ')] = AC_SPACE;
        cls[static_cast<uint8_t>('\t')] = AC_SPACE;
        cls[static_cast<uint8_t>('\v')] = AC_SPACE;
        cls[static_cast<uint8_t>('\f')] = AC_SPACE;
        cls[static_cast<uint8_t>('\r')] = AC_SPACE | AC_CRLF;
        cls[static_cast<uint8_t>('\n')] = AC_SPACE | AC_CRLF;
    }
};

inline const AsciiTable& ascii_table() noexcept {
    static const AsciiTable t;
    return t;
}

inline bool is_ascii_alpha(uint8_t c) noexcept {
    return (ascii_table().cls[c] & (AC_LOWER | AC_UPPER)) != 0;
}
inline bool is_ascii_upper(uint8_t c) noexcept { return (ascii_table().cls[c] & AC_UPPER) != 0; }
inline bool is_ascii_lower(uint8_t c) noexcept { return (ascii_table().cls[c] & AC_LOWER) != 0; }
inline bool is_ascii_digit(uint8_t c) noexcept { return (ascii_table().cls[c] & AC_DIGIT) != 0; }
inline bool is_ascii_alnum(uint8_t c) noexcept {
    return (ascii_table().cls[c] & (AC_LOWER | AC_UPPER | AC_DIGIT)) != 0;
}
inline bool is_ascii_space(uint8_t c) noexcept { return (ascii_table().cls[c] & AC_SPACE) != 0; }
inline bool is_ascii_crlf(uint8_t c) noexcept { return (ascii_table().cls[c] & AC_CRLF) != 0; }

inline size_t match_contraction(const uint8_t* s, size_t p, size_t end) noexcept {
    if (p + 2 > end || s[p] != '\'') return 0;
    uint8_t c1 = s[p + 1] | 0x20;
    if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') return 2;
    if (p + 3 <= end) {
        uint8_t c2 = s[p + 2] | 0x20;
        if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) return 3;
    }
    return 0;
}

inline bool is_all_ascii(const uint8_t* data, size_t len) noexcept {
    size_t i = 0;
    uint64_t acc = 0;
    while (i + 8 <= len) {
        uint64_t w;
        std::memcpy(&w, data + i, 8);
        acc |= w;
        i += 8;
    }
    if ((acc & 0x8080808080808080ULL) != 0) return false;
    while (i < len) {
        if (data[i++] & 0x80) return false;
    }
    return true;
}

template <int Mode>
inline size_t scan_ascii_piece(const uint8_t* s, size_t pos, size_t len) noexcept {
    constexpr bool is_o200k_family = (Mode == PRETOK_O200K || Mode == PRETOK_TEKKEN);
    constexpr bool has_contractions = (Mode == PRETOK_O200K || Mode == PRETOK_QWEN2 || Mode == PRETOK_CL100K);
    constexpr size_t max_digits = (Mode == PRETOK_O200K || Mode == PRETOK_CL100K) ? 3 : 1;
    constexpr bool punct_eats_slash = (Mode == PRETOK_O200K || Mode == PRETOK_TEKKEN);

    uint8_t c = s[pos];

    if constexpr (!is_o200k_family && has_contractions) {
        if (c == '\'') {
            size_t clen = match_contraction(s, pos, len);
            if (clen) return pos + clen;
        }
    }

    if constexpr (is_o200k_family) {
        size_t start = pos;
        if (!is_ascii_alnum(c) && !is_ascii_crlf(c)) {
            if (pos + 1 < len && is_ascii_alpha(s[pos + 1])) {
                start = pos + 1;
            }
        }
        if (start > pos || is_ascii_alpha(c)) {
            size_t p = start;
            if (is_ascii_upper(s[p])) {
                while (p < len && is_ascii_upper(s[p])) ++p;
                while (p < len && is_ascii_lower(s[p])) ++p;
            } else {
                while (p < len && is_ascii_lower(s[p])) ++p;
            }
            if constexpr (has_contractions) {
                p += match_contraction(s, p, len);
            }
            return p;
        }
    } else {
        size_t start = pos;
        if (!is_ascii_alnum(c) && !is_ascii_crlf(c)) {
            if (pos + 1 < len && is_ascii_alpha(s[pos + 1])) {
                start = pos + 1;
            }
        }
        if (start > pos || is_ascii_alpha(c)) {
            size_t p = start;
            while (p < len && is_ascii_alpha(s[p])) ++p;
            return p;
        }
    }

    if (is_ascii_digit(c)) {
        size_t p = pos + 1;
        size_t lim = std::min(len, pos + max_digits);
        while (p < lim && is_ascii_digit(s[p])) ++p;
        return p;
    }

    {
        size_t p = pos;
        if (c == ' ' && pos + 1 < len && !is_ascii_space(s[pos + 1]) && !is_ascii_alnum(s[pos + 1])) {
            p = pos + 1;
        }
        if (!is_ascii_space(s[p]) && !is_ascii_alnum(s[p])) {
            ++p;
            while (p < len && !is_ascii_space(s[p]) && !is_ascii_alnum(s[p])) ++p;
            if constexpr (punct_eats_slash) {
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
        while (p < len && is_ascii_space(s[p])) {
            if (is_ascii_crlf(s[p])) last_crlf = p;
            ++p;
        }
        if (last_crlf != len) return last_crlf + 1;
        if (p == len) return p;
        if (p - pos > 1) return p - 1;
        return p;
    }
}

// Check whether every UTF-8 codepoint in [data, data+len) is an assigned BMP codepoint
// (and, if require_nfc_clean, has no UC_NFC_MAYBE flag).
inline bool is_native_unicode_safe(const uint8_t* data, size_t len, bool require_nfc_clean) noexcept {
    if (!g_bmp_initialized) return false;
    const uint8_t* p = data;
    const uint8_t* pe = data + len;
    while (p < pe) {
        if (*p < 0x80) {
            ++p;
            continue;
        }
        int32_t cp = decode_utf8_cp(p, pe);
        uint8_t entry = bmp_entry(cp);
        if ((entry & UC_CAT_MASK) == UC_FALLBACK) return false;
        if (require_nfc_clean && (entry & UC_NFC_MAYBE)) return false;
    }
    return true;
}

// Peek UTF-8 codepoint at s[pos..len) and return (cp, next_pos, cat).
inline void peek_cp(const uint8_t* s, size_t pos, size_t len, int32_t& cp, size_t& next_pos, uint8_t& cat) noexcept {
    const uint8_t* p = s + pos;
    cp = decode_utf8_cp(p, s + len);
    next_pos = static_cast<size_t>(p - s);
    cat = bmp_entry(cp) & UC_CAT_MASK;
}

inline bool uc_is_letter(uint8_t cat) noexcept {
    return cat == UC_LL || cat == UC_UU || cat == UC_LM_LO;
}
inline bool uc_is_o200k_upper_grp(uint8_t cat) noexcept {
    return cat == UC_UU || cat == UC_LM_LO || cat == UC_MARK;
}
inline bool uc_is_o200k_lower_grp(uint8_t cat) noexcept {
    return cat == UC_LL || cat == UC_LM_LO || cat == UC_MARK;
}
inline bool uc_is_o200k_word_char(uint8_t cat) noexcept {
    return cat == UC_LL || cat == UC_UU || cat == UC_LM_LO || cat == UC_MARK;
}
inline bool uc_is_alnum(uint8_t cat) noexcept {
    return uc_is_letter(cat) || cat == UC_NUM;
}
inline bool uc_is_punct(uint8_t cat) noexcept {
    // [^\s\p{L}\p{N}]: OTHER or MARK (note MARK is NOT \p{L}, NOT \p{N}, NOT \s).
    return cat == UC_OTHER || cat == UC_MARK;
}

// Exact full-BMP Unicode pre-tokenizer scanner for O200K / TEKKEN / QWEN2 / CL100K.
// Precondition: is_native_unicode_safe(s, len, ...) == true (every cp is valid assigned BMP).
template <int Mode>
inline size_t scan_unicode_piece(const uint8_t* s, size_t pos, size_t len) noexcept {
    constexpr bool is_o200k_family = (Mode == PRETOK_O200K || Mode == PRETOK_TEKKEN);
    constexpr bool has_contractions = (Mode == PRETOK_O200K || Mode == PRETOK_QWEN2 || Mode == PRETOK_CL100K);
    constexpr size_t max_digits = (Mode == PRETOK_O200K || Mode == PRETOK_CL100K) ? 3 : 1;
    constexpr bool punct_eats_slash = (Mode == PRETOK_O200K || Mode == PRETOK_TEKKEN);

    int32_t cp0;
    size_t np0;
    uint8_t cat0;
    peek_cp(s, pos, len, cp0, np0, cat0);

    // Qwen2 / CL100K Branch 0: ASCII contraction (?i:'s|'t|'re|'ve|'m|'ll|'d)
    if constexpr (!is_o200k_family && has_contractions) {
        if (cp0 == '\'') {
            size_t clen = match_contraction(s, pos, len);
            if (clen) return pos + clen;
        }
    }

    if constexpr (is_o200k_family) {
        // Branch 1: [^\r\n\p{L}\p{N}]?[Lu Lt Lm Lo M]*[Ll Lm Lo M]+(contraction)?
        // Branch 2: [^\r\n\p{L}\p{N}]?[Lu Lt Lm Lo M]+[Ll Lm Lo M]*(contraction)?
        // Test if a prefix char [^\r\n\p{L}\p{N}] is followed by a word char [Lu Lt Lm Lo M Ll].
        auto try_word_from = [&](size_t wstart) -> size_t {
            if (wstart >= len) return 0;
            int32_t c;
            size_t np;
            uint8_t cat;
            peek_cp(s, wstart, len, c, np, cat);
            if (!uc_is_o200k_word_char(cat)) return 0;

            // Scan maximal run R of upper-group chars [Lu Lt Lm Lo M], tracking last BOTH char [Lm Lo M].
            size_t p = wstart;
            size_t last_both_end = 0;
            while (p < len) {
                peek_cp(s, p, len, c, np, cat);
                if (!uc_is_o200k_upper_grp(cat)) break;
                if (cat == UC_LM_LO || cat == UC_MARK) last_both_end = np;
                p = np;
            }
            // If next char after R is Ll: Branch 1 eats R + [Ll Lm Lo M]+!
            if (p < len) {
                peek_cp(s, p, len, c, np, cat);
                if (cat == UC_LL) {
                    p = np;
                    while (p < len) {
                        peek_cp(s, p, len, c, np, cat);
                        if (!uc_is_o200k_lower_grp(cat)) break;
                        p = np;
                    }
                    if constexpr (has_contractions) p += match_contraction(s, p, len);
                    return p;
                }
            }
            // No Ll after R. If R contained any [Lm Lo M], Branch 1 succeeds ending at last_both_end!
            if (last_both_end > 0) {
                size_t end_p = last_both_end;
                if constexpr (has_contractions) end_p += match_contraction(s, end_p, len);
                return end_p;
            }
            // Otherwise R is non-empty pure [Lu Lt]+ -> Branch 1 fails, Branch 2 succeeds with R!
            if (p > wstart) {
                size_t end_p = p;
                if constexpr (has_contractions) end_p += match_contraction(s, end_p, len);
                return end_p;
            }
            return 0;
        };

        bool can_be_prefix = (cp0 != '\r' && cp0 != '\n' && !uc_is_alnum(cat0));
        // Note: if cat0 == UC_MARK, cp0 is BOTH a valid prefix AND a valid word char!
        // In Branch 1, prefix is greedy: try with prefix first; if Branch 1 matches with prefix, take it;
        // else if Branch 1 matches without prefix (when cat0 == UC_MARK), take that BEFORE Branch 2 with prefix!
        if (can_be_prefix && np0 < len) {
            int32_t cp1;
            size_t np1;
            uint8_t cat1;
            peek_cp(s, np0, len, cp1, np1, cat1);
            if (uc_is_o200k_word_char(cat1)) {
                if (cat0 != UC_MARK) {
                    // cp0 is NOT a word char, so prefix MUST be consumed for Branch 1 or Branch 2.
                    size_t end_p = try_word_from(np0);
                    if (end_p > 0) return end_p;
                } else {
                    // Rare case: cp0 is a combining mark followed by another word char.
                    // Check Branch 1 with prefix vs without prefix, then Branch 2.
                    // Branch 1 from np0 matches iff run from np0 hits Ll or [Lm Lo M].
                    size_t p = np0;
                    size_t last_b = 0;
                    bool hit_ll = false;
                    while (p < len) {
                        peek_cp(s, p, len, cp1, np1, cat1);
                        if (!uc_is_o200k_upper_grp(cat1)) break;
                        if (cat1 == UC_LM_LO || cat1 == UC_MARK) last_b = np1;
                        p = np1;
                    }
                    if (p < len) {
                        peek_cp(s, p, len, cp1, np1, cat1);
                        if (cat1 == UC_LL) {
                            hit_ll = true;
                            p = np1;
                            while (p < len) {
                                peek_cp(s, p, len, cp1, np1, cat1);
                                if (!uc_is_o200k_lower_grp(cat1)) break;
                                p = np1;
                            }
                        }
                    }
                    if (hit_ll) {
                        if constexpr (has_contractions) p += match_contraction(s, p, len);
                        return p;
                    }
                    if (last_b > 0) {
                        if constexpr (has_contractions) last_b += match_contraction(s, last_b, len);
                        return last_b;
                    }
                    // Branch 1 with prefix failed, so Branch 1 without prefix consumes cp0 (MARK) alone!
                    size_t end_p = np0;
                    if constexpr (has_contractions) end_p += match_contraction(s, end_p, len);
                    return end_p;
                }
            }
        }
        if (uc_is_o200k_word_char(cat0)) {
            size_t end_p = try_word_from(pos);
            if (end_p > 0) return end_p;
        }
    } else {
        // Qwen2 / CL100K Branch 1: [^\r\n\p{L}\p{N}]?\p{L}+
        size_t start = pos;
        if (cp0 != '\r' && cp0 != '\n' && !uc_is_alnum(cat0) && np0 < len) {
            int32_t cp1;
            size_t np1;
            uint8_t cat1;
            peek_cp(s, np0, len, cp1, np1, cat1);
            if (uc_is_letter(cat1)) start = np0;
        }
        if (start > pos || uc_is_letter(cat0)) {
            size_t p = start;
            int32_t c;
            size_t np;
            uint8_t cat;
            while (p < len) {
                peek_cp(s, p, len, c, np, cat);
                if (!uc_is_letter(cat)) break;
                p = np;
            }
            return p;
        }
    }

    // Digit branch: \p{N}{1,3} or \p{N}
    if (cat0 == UC_NUM) {
        size_t p = np0;
        size_t cnt = 1;
        while (cnt < max_digits && p < len) {
            int32_t c;
            size_t np;
            uint8_t cat;
            peek_cp(s, p, len, c, np, cat);
            if (cat != UC_NUM) break;
            p = np;
            ++cnt;
        }
        return p;
    }

    // Punctuation branch:  ?[^\s\p{L}\p{N}]+[\r\n/]* (or [\r\n]*)
    {
        size_t p = pos;
        uint8_t pcat = cat0;
        size_t pnp = np0;
        if (cp0 == ' ' && np0 < len) {
            int32_t cp1;
            size_t np1;
            uint8_t cat1;
            peek_cp(s, np0, len, cp1, np1, cat1);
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
                peek_cp(s, p, len, c, np, cat);
                if (!uc_is_punct(cat)) break;
                p = np;
            }
            if constexpr (punct_eats_slash) {
                while (p < len && (s[p] == '\r' || s[p] == '\n' || s[p] == '/')) ++p;
            } else {
                while (p < len && (s[p] == '\r' || s[p] == '\n')) ++p;
            }
            return p;
        }
    }

    // Whitespace branches: \s*[\r\n]+ | \s+(?!\S) | \s+
    {
        size_t p = pos;
        size_t last_crlf = len;
        size_t prev_p = pos;
        size_t ws_count = 0;
        while (p < len) {
            int32_t c;
            size_t np;
            uint8_t cat;
            peek_cp(s, p, len, c, np, cat);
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

// ---------------------------------------------------------------------------
// Native BPE Tokenizer state (loaded dynamically with parallel merge parsing)
// ---------------------------------------------------------------------------

struct NativeTokenizer {
    int32_t pretok_mode = 0;
    bool is_byte_level = false;
    bool ignore_merges = false;
    bool byte_fallback = false;
    bool has_nfc = false;
    bool fallback_non_ascii = false;
    int32_t sp_id = -1;
    int32_t single_byte_id[256];
    int32_t byte_fallback_id[256];
    BytesIdMap vocab_map;
    MergeTable merge_map;
    GuardMatcher guard;
    bool ready = false;
    std::string error_msg;

    NativeTokenizer() {
        for (int i = 0; i < 256; ++i) {
            single_byte_id[i] = -1;
            byte_fallback_id[i] = -1;
        }
    }

    bool load_json(const uint8_t* json_data, size_t json_len, bool want_byte_level,
                   bool want_ignore_merges, bool want_byte_fallback, int32_t want_pretok_mode,
                   bool want_has_nfc, bool want_fallback_non_ascii,
                   const char* const* guard_strs, const uint32_t* guard_lens, size_t n_guards,
                   bool auto_space_nl_analysis, int32_t num_threads, bool& out_ascii_subsplit) {
        is_byte_level = want_byte_level;
        ignore_merges = want_ignore_merges;
        byte_fallback = want_byte_fallback;
        pretok_mode = want_pretok_mode;
        has_nfc = want_has_nfc;
        fallback_non_ascii = want_fallback_non_ascii;
        out_ascii_subsplit = true;

        guard.clear();
        for (size_t i = 0; i < n_guards; ++i) {
            guard.add(reinterpret_cast<const uint8_t*>(guard_strs[i]), guard_lens[i]);
        }
        static constexpr uint8_t SP_UTF8[3] = {0xE2, 0x96, 0x81};
        if (!is_byte_level) {
            // Guard literal U+2581 in raw input via the fused guard pass (zero extra corpus scan).
            guard.add(SP_UTF8, 3);
        }

        // Locate "model" -> "vocab" and "merges" using exact JSON cursor.
        JsonCursor cur{json_data, json_data + json_len};
        cur.skip_ws();
        if (cur.p >= cur.end || *cur.p != '{') {
            error_msg = "JSON root is not an object";
            return false;
        }
        ++cur.p;

        const uint8_t* vocab_ptr = nullptr;
        const uint8_t* vocab_end = nullptr;
        const uint8_t* merges_ptr = nullptr;
        const uint8_t* merges_end = nullptr;
        std::string key;
        std::string tmp_str;

        while (cur.p < cur.end) {
            cur.skip_ws();
            if (cur.p >= cur.end || *cur.p == '}') break;
            if (*cur.p == ',') { ++cur.p; continue; }
            if (!cur.parse_string(key)) { error_msg = "malformed root key"; return false; }
            cur.skip_ws();
            if (cur.p >= cur.end || *cur.p != ':') return false;
            ++cur.p;
            cur.skip_ws();
            if (key == "model") {
                if (cur.p >= cur.end || *cur.p != '{') return false;
                ++cur.p;
                while (cur.p < cur.end) {
                    cur.skip_ws();
                    if (cur.p >= cur.end || *cur.p == '}') { ++cur.p; break; }
                    if (*cur.p == ',') { ++cur.p; continue; }
                    if (!cur.parse_string(key)) return false;
                    cur.skip_ws();
                    if (cur.p >= cur.end || *cur.p != ':') return false;
                    ++cur.p;
                    cur.skip_ws();
                    if (key == "vocab") {
                        vocab_ptr = cur.p;
                        if (!cur.skip_value()) return false;
                        vocab_end = cur.p;
                    } else if (key == "merges") {
                        merges_ptr = cur.p;
                        if (!cur.skip_value()) return false;
                        merges_end = cur.p;
                    } else {
                        if (!cur.skip_value()) return false;
                    }
                }
                break;
            } else {
                if (!cur.skip_value()) return false;
            }
        }

        if (!vocab_ptr || !merges_ptr) {
            error_msg = "missing model.vocab or model.merges";
            return false;
        }

        BytesIdMap raw_vocab;
        size_t est_vocab = std::max<size_t>(4096, static_cast<size_t>(vocab_end - vocab_ptr) / 14);
        raw_vocab.init(est_vocab, static_cast<size_t>(vocab_end - vocab_ptr));
        vocab_map.init(est_vocab, static_cast<size_t>(vocab_end - vocab_ptr));

        const auto& bl = byte_level_tables();
        std::vector<uint8_t> decoded_bytes;
        decoded_bytes.reserve(256);

        // Parse "vocab": { "token": id, ... }
        JsonCursor vc{vocab_ptr, vocab_end};
        vc.skip_ws();
        if (vc.p >= vc.end || *vc.p != '{') return false;
        ++vc.p;

        size_t extra_sp_guards = 0;
        bool ascii_subsplit = true;

        while (vc.p < vc.end) {
            vc.skip_ws();
            if (vc.p >= vc.end || *vc.p == '}') break;
            if (*vc.p == ',') { ++vc.p; continue; }
            if (!vc.parse_string(tmp_str)) return false;
            vc.skip_ws();
            if (vc.p >= vc.end || *vc.p != ':') return false;
            ++vc.p;
            int32_t id = -1;
            if (!vc.parse_int32(id)) return false;

            const auto* sdata = reinterpret_cast<const uint8_t*>(tmp_str.data());
            size_t slen = tmp_str.size();
            raw_vocab.insert_if_absent(sdata, slen, id);

            if (is_byte_level) {
                decoded_bytes.clear();
                const uint8_t* p = sdata;
                const uint8_t* pe = sdata + slen;
                bool ok = true;
                while (p < pe) {
                    int32_t cp = decode_utf8_cp(p, pe);
                    if (cp < 0 || cp >= 512 || bl.unicode_to_byte[cp] < 0) {
                        ok = false;
                        break;
                    }
                    decoded_bytes.push_back(static_cast<uint8_t>(bl.unicode_to_byte[cp]));
                }
                if (ok && !decoded_bytes.empty()) {
                    vocab_map.insert_if_absent(decoded_bytes.data(), decoded_bytes.size(), id);
                    if (decoded_bytes.size() == 1) {
                        single_byte_id[decoded_bytes[0]] = id;
                    }
                }
            } else {
                vocab_map.insert_if_absent(sdata, slen, id);
                if (slen == 3 && sdata[0] == SP_UTF8[0] && sdata[1] == SP_UTF8[1] && sdata[2] == SP_UTF8[2]) {
                    sp_id = id;
                }
                if (slen == 6 && sdata[0] == '<' && sdata[1] == '0' && sdata[2] == 'x' && sdata[5] == '>') {
                    int hi = JsonCursor::hex_val(sdata[3]);
                    int lo = JsonCursor::hex_val(sdata[4]);
                    if (hi >= 0 && lo >= 0) {
                        byte_fallback_id[(hi << 4) | lo] = id;
                    }
                }
                if (auto_space_nl_analysis && slen > 0) {
                    bool all_sp = true;
                    bool has_sp_after_first = false;
                    bool all_nl = true;
                    bool has_nl = false;
                    size_t cp_idx = 0;
                    const uint8_t* p = sdata;
                    const uint8_t* pe = sdata + slen;
                    while (p < pe) {
                        int32_t cp = decode_utf8_cp(p, pe);
                        if (cp == 0x2581) {
                            if (cp_idx > 0) has_sp_after_first = true;
                            all_nl = false;
                        } else {
                            all_sp = false;
                            if (cp == '\n') has_nl = true;
                            else all_nl = false;
                        }
                        ++cp_idx;
                    }
                    bool crosses_space = has_sp_after_first && !all_sp;
                    bool crosses_nl = has_nl && cp_idx > 1 && !all_nl;
                    if (crosses_space || crosses_nl) {
                        std::string g;
                        g.reserve(slen);
                        for (size_t i = 0; i < slen;) {
                            if (i + 3 <= slen && sdata[i] == SP_UTF8[0] && sdata[i + 1] == SP_UTF8[1] &&
                                sdata[i + 2] == SP_UTF8[2]) {
                                g.push_back(' ');
                                i += 3;
                            } else {
                                g.push_back(static_cast<char>(sdata[i++]));
                            }
                        }
                        guard.add(reinterpret_cast<const uint8_t*>(g.data()), g.size());
                        ++extra_sp_guards;
                        if (extra_sp_guards > 64) {
                            error_msg = "too many cross-space/nl vocab tokens";
                            return false;
                        }
                    } else if (ascii_subsplit && cp_idx > 1 && sdata[0] != '<' && sdata[0] != '[') {
                        const uint8_t* rest = sdata;
                        size_t rest_len = slen;
                        if (slen >= 3 && sdata[0] == SP_UTF8[0] && sdata[1] == SP_UTF8[1] && sdata[2] == SP_UTF8[2]) {
                            rest += 3;
                            rest_len -= 3;
                        }
                        if (rest_len > 1 && is_all_ascii(rest, rest_len)) {
                            bool has_alpha = false;
                            bool has_non_alpha = false;
                            bool has_digit = false;
                            for (size_t i = 0; i < rest_len; ++i) {
                                if (is_ascii_alpha(rest[i])) has_alpha = true;
                                else has_non_alpha = true;
                                if (is_ascii_digit(rest[i])) has_digit = true;
                            }
                            if ((has_alpha && has_non_alpha) || has_digit) {
                                ascii_subsplit = false;
                            }
                        }
                    }
                }
            }
        }

        if (is_byte_level) {
            for (int b = 0; b < 256; ++b) {
                if (single_byte_id[b] < 0) {
                    error_msg = "byte-level vocab missing single byte";
                    return false;
                }
            }
        } else {
            if (sp_id < 0 || !byte_fallback) {
                error_msg = "space_nl missing U+2581 or byte_fallback";
                return false;
            }
            for (int b = 0; b < 256; ++b) {
                if (byte_fallback_id[b] < 0) {
                    error_msg = "byte_fallback vocab missing <0xXX>";
                    return false;
                }
            }
            out_ascii_subsplit = ascii_subsplit;
            if (auto_space_nl_analysis) {
                pretok_mode = ascii_subsplit ? PRETOK_SPACE_NL_ASCII : PRETOK_SPACE_NL;
            }
        }

        // Parallel "merges" parsing & raw_vocab lookup across num_threads std::threads!
        JsonCursor mc{merges_ptr, merges_end};
        mc.skip_ws();
        if (mc.p >= mc.end || *mc.p != '[') return false;
        const uint8_t* m_body = mc.p + 1;
        const uint8_t* m_end = merges_end;
        while (m_end > m_body && (*(m_end - 1) == ' ' || *(m_end - 1) == '\t' || *(m_end - 1) == '\n' ||
                                  *(m_end - 1) == '\r')) {
            --m_end;
        }
        if (m_end > m_body && *(m_end - 1) == ']') {
            --m_end;
        }
        // Detect element format: pair-array (["a","b"]) vs flat string ("a b").
        JsonCursor probe_mc{m_body, m_end};
        probe_mc.skip_ws();
        bool pair_array_fmt = (probe_mc.p < probe_mc.end && *probe_mc.p == '[');

        struct ResolvedMerge {
            int32_t left;
            int32_t right;
            int32_t merged;
            uint32_t local_rank_delta;
        };

        int32_t n_thr = std::max<int32_t>(1, std::min<int32_t>(num_threads, 16));
        size_t m_bytes = static_cast<size_t>(m_end - m_body);
        if (m_bytes < 65536) n_thr = 1;

        // Exact single-pass depth-tracked cut finder (immune to escaped quotes or brackets inside tokens).
        std::vector<const uint8_t*> cuts;
        cuts.reserve(static_cast<size_t>(n_thr + 1));
        cuts.push_back(m_body);
        if (n_thr > 1) {
            size_t step = m_bytes / static_cast<size_t>(n_thr);
            const uint8_t* q = m_body;
            int depth = 0;
            size_t next_cut_idx = 1;
            const uint8_t* next_target = m_body + step;
            while (q < m_end && next_cut_idx < static_cast<size_t>(n_thr)) {
                uint8_t c = *q++;
                if (c == '"') {
                    while (q < m_end) {
                        uint8_t sc = *q++;
                        if (sc == '"') break;
                        if (sc == '\\' && q < m_end) ++q;
                    }
                } else if (c == '[') {
                    ++depth;
                } else if (c == ']') {
                    --depth;
                } else if (c == ',' && depth == 0 && q >= next_target) {
                    cuts.push_back(q);
                    ++next_cut_idx;
                    next_target = m_body + step * next_cut_idx;
                }
            }
        }
        cuts.push_back(m_end);

        size_t actual_chunks = cuts.size() - 1;
        std::vector<std::vector<ResolvedMerge>> chunk_merges(actual_chunks);
        std::vector<uint32_t> chunk_ranks(actual_chunks, 0);
        std::vector<int> chunk_ok(actual_chunks, 1);

        auto parse_merge_chunk = [&](size_t ci) {
            JsonCursor cm{cuts[ci], cuts[ci + 1]};
            auto& out = chunk_merges[ci];
            out.reserve(static_cast<size_t>(cuts[ci + 1] - cuts[ci]) / 12 + 16);
            std::string s1, s2, mstr;
            s1.reserve(64);
            s2.reserve(64);
            mstr.reserve(128);
            uint32_t local_rank = 0;

            while (cm.p < cm.end) {
                cm.skip_ws();
                if (cm.p >= cm.end) break;
                if (*cm.p == ',') { ++cm.p; continue; }
                if (pair_array_fmt) {
                    if (*cm.p != '[') { chunk_ok[ci] = 0; return; }
                    ++cm.p;
                    cm.skip_ws();
                    if (!cm.parse_string(s1)) { chunk_ok[ci] = 0; return; }
                    cm.skip_ws();
                    if (cm.p >= cm.end || *cm.p != ',') { chunk_ok[ci] = 0; return; }
                    ++cm.p;
                    cm.skip_ws();
                    if (!cm.parse_string(s2)) { chunk_ok[ci] = 0; return; }
                    cm.skip_ws();
                    if (cm.p >= cm.end || *cm.p != ']') { chunk_ok[ci] = 0; return; }
                    ++cm.p;
                } else {
                    if (*cm.p != '"') { chunk_ok[ci] = 0; return; }
                    if (!cm.parse_string(mstr)) { chunk_ok[ci] = 0; return; }
                    size_t sp = mstr.find(' ');
                    if (sp == std::string::npos) { ++local_rank; continue; }
                    s1.assign(mstr.data(), sp);
                    s2.assign(mstr.data() + sp + 1, mstr.size() - sp - 1);
                }

                int32_t lid = raw_vocab.find(reinterpret_cast<const uint8_t*>(s1.data()), s1.size());
                int32_t rid = raw_vocab.find(reinterpret_cast<const uint8_t*>(s2.data()), s2.size());
                if (lid >= 0 && rid >= 0) {
                    mstr.clear();
                    mstr.append(s1);
                    mstr.append(s2);
                    int32_t mid = raw_vocab.find(reinterpret_cast<const uint8_t*>(mstr.data()), mstr.size());
                    if (mid >= 0) {
                        out.push_back(ResolvedMerge{lid, rid, mid, local_rank});
                    }
                }
                ++local_rank;
            }
            chunk_ranks[ci] = local_rank;
        };

        if (actual_chunks == 1) {
            parse_merge_chunk(0);
        } else {
            std::vector<std::thread> threads;
            threads.reserve(actual_chunks);
            for (size_t ci = 0; ci < actual_chunks; ++ci) threads.emplace_back(parse_merge_chunk, ci);
            for (auto& th : threads) th.join();
        }

        size_t total_valid_merges = 0;
        for (size_t ci = 0; ci < actual_chunks; ++ci) {
            if (!chunk_ok[ci]) {
                error_msg = "malformed merge entry";
                return false;
            }
            total_valid_merges += chunk_merges[ci].size();
        }

        merge_map.init(std::max<size_t>(64, total_valid_merges));
        uint32_t base_rank = 0;
        for (size_t ci = 0; ci < actual_chunks; ++ci) {
            for (const auto& rm : chunk_merges[ci]) {
                merge_map.insert_if_absent(rm.left, rm.right, base_rank + rm.local_rank_delta, rm.merged);
            }
            base_rank += chunk_ranks[ci];
        }

        guard.finalize();
        ready = true;
        return true;
    }

    void merge_symbols_exact(std::vector<int32_t>& ids) const {
        size_t n = ids.size();
        if (n <= 1) return;

        if (n <= 48) {
            int32_t* arr = ids.data();
            while (n > 1) {
                uint32_t best_rank = std::numeric_limits<uint32_t>::max();
                size_t best_pos = 0;
                int32_t best_merged = -1;
                for (size_t i = 0; i + 1 < n; ++i) {
                    uint32_t r;
                    int32_t m;
                    if (merge_map.find(arr[i], arr[i + 1], r, m)) {
                        if (r < best_rank) {
                            best_rank = r;
                            best_pos = i;
                            best_merged = m;
                        }
                    }
                }
                if (best_rank == std::numeric_limits<uint32_t>::max()) break;
                arr[best_pos] = best_merged;
                std::memmove(arr + best_pos + 1, arr + best_pos + 2, (n - best_pos - 2) * sizeof(int32_t));
                --n;
            }
            ids.resize(n);
            return;
        }

        struct Node {
            int32_t id;
            int32_t prev;
            int32_t next;
            bool alive;
        };
        struct HeapItem {
            uint32_t rank;
            int32_t pos;
            int32_t left_id;
            int32_t right_id;
            int32_t merged_id;
            bool operator>(const HeapItem& o) const noexcept {
                if (rank != o.rank) return rank > o.rank;
                return pos > o.pos;
            }
        };

        std::vector<Node> nodes(n);
        for (size_t i = 0; i < n; ++i) {
            nodes[i] = Node{
                ids[i],
                static_cast<int32_t>(i) - 1,
                (i + 1 < n) ? static_cast<int32_t>(i) + 1 : -1,
                true,
            };
        }
        std::priority_queue<HeapItem, std::vector<HeapItem>, std::greater<HeapItem>> pq;
        for (size_t i = 0; i + 1 < n; ++i) {
            uint32_t r;
            int32_t m;
            if (merge_map.find(nodes[i].id, nodes[i + 1].id, r, m)) {
                pq.push(HeapItem{r, static_cast<int32_t>(i), nodes[i].id, nodes[i + 1].id, m});
            }
        }
        while (!pq.empty()) {
            HeapItem top = pq.top();
            pq.pop();
            int32_t i = top.pos;
            if (!nodes[i].alive) continue;
            int32_t j = nodes[i].next;
            if (j < 0 || !nodes[j].alive) continue;
            if (nodes[i].id != top.left_id || nodes[j].id != top.right_id) continue;

            nodes[i].id = top.merged_id;
            nodes[j].alive = false;
            int32_t k = nodes[j].next;
            nodes[i].next = k;
            if (k >= 0) nodes[k].prev = i;

            int32_t p = nodes[i].prev;
            if (p >= 0 && nodes[p].alive) {
                uint32_t r;
                int32_t m;
                if (merge_map.find(nodes[p].id, nodes[i].id, r, m)) {
                    pq.push(HeapItem{r, p, nodes[p].id, nodes[i].id, m});
                }
            }
            if (k >= 0 && nodes[k].alive) {
                uint32_t r;
                int32_t m;
                if (merge_map.find(nodes[i].id, nodes[k].id, r, m)) {
                    pq.push(HeapItem{r, i, nodes[i].id, nodes[k].id, m});
                }
            }
        }

        ids.clear();
        for (int32_t cur = 0; cur >= 0; cur = nodes[cur].next) {
            if (nodes[cur].alive) ids.push_back(nodes[cur].id);
        }
    }

    inline void encode_piece_cached(
        const uint8_t* ptr, size_t len, FastShortCache& fast_l2, PieceCache& cache,
        std::vector<int32_t>& tmp_ids, std::vector<int32_t>& out
    ) const {
        if (len == 0) return;

        uint64_t pk = 0;
        if (len <= 7) {
            pk = FastShortCache::pack_key(ptr, len);
            if (fast_l2.lookup_and_emit(pk, out)) return;
        }

        uint64_t h = hash_bytes(ptr, len);

        if (is_byte_level && ignore_merges) {
            int32_t direct = vocab_map.find_with_hash(ptr, len, h);
            if (direct >= 0) {
                out.push_back(direct);
                if (pk) fast_l2.store(pk, direct);
                return;
            }
        }

        if (cache.lookup_and_emit(ptr, len, h, out)) return;

        tmp_ids.clear();
        if (is_byte_level) {
            tmp_ids.reserve(len);
            for (size_t i = 0; i < len; ++i) {
                tmp_ids.push_back(single_byte_id[ptr[i]]);
            }
        } else {
            const uint8_t* p = ptr;
            const uint8_t* pe = ptr + len;
            while (p < pe) {
                if (*p == ' ') {
                    tmp_ids.push_back(sp_id);
                    ++p;
                } else {
                    const uint8_t* cp_start = p;
                    int32_t cp = decode_utf8_cp(p, pe);
                    if (cp < 0) {
                        tmp_ids.push_back(byte_fallback_id[*cp_start]);
                        p = cp_start + 1;
                    } else {
                        size_t cp_len = static_cast<size_t>(p - cp_start);
                        int32_t cid = vocab_map.find(cp_start, cp_len);
                        if (cid >= 0) {
                            tmp_ids.push_back(cid);
                        } else {
                            for (const uint8_t* b = cp_start; b < p; ++b) {
                                tmp_ids.push_back(byte_fallback_id[*b]);
                            }
                        }
                    }
                }
            }
        }

        merge_symbols_exact(tmp_ids);
        out.insert(out.end(), tmp_ids.begin(), tmp_ids.end());
        if (pk && tmp_ids.size() == 1) {
            fast_l2.store(pk, tmp_ids[0]);
        }
        cache.insert(ptr, len, h, tmp_ids.data(), tmp_ids.size());
    }

    template <int Mode>
    inline void encode_ascii_span(
        const uint8_t* ptr, size_t len, FastShortCache& fast_l2, PieceCache& cache,
        std::vector<int32_t>& tmp_ids, std::vector<int32_t>& out
    ) const {
        size_t pos = 0;
        while (pos < len) {
            size_t next = scan_ascii_piece<Mode>(ptr, pos, len);
            encode_piece_cached(ptr + pos, next - pos, fast_l2, cache, tmp_ids, out);
            pos = next;
        }
    }

    template <int Mode>
    inline void encode_unicode_span(
        const uint8_t* ptr, size_t len, FastShortCache& fast_l2, PieceCache& cache,
        std::vector<int32_t>& tmp_ids, std::vector<int32_t>& out
    ) const {
        size_t pos = 0;
        while (pos < len) {
            size_t next = scan_unicode_piece<Mode>(ptr, pos, len);
            encode_piece_cached(ptr + pos, next - pos, fast_l2, cache, tmp_ids, out);
            pos = next;
        }
    }

    inline void encode_space_nl_subpiece_ascii(
        const uint8_t* ptr, size_t len, FastShortCache& fast_l2, PieceCache& cache,
        std::vector<int32_t>& tmp_ids, std::vector<int32_t>& out
    ) const {
        size_t pos = 0;
        while (pos < len) {
            size_t start = pos;
            if (ptr[pos] == '\n') {
                while (pos < len && ptr[pos] == '\n') ++pos;
            } else {
                size_t sp_end = pos;
                while (sp_end < len && ptr[sp_end] == ' ') ++sp_end;
                if (sp_end == len || ptr[sp_end] == '\n') {
                    pos = sp_end;
                } else {
                    uint8_t c = ptr[sp_end];
                    if (is_ascii_alpha(c)) {
                        pos = sp_end + 1;
                        while (pos < len && is_ascii_alpha(ptr[pos])) ++pos;
                    } else if (is_ascii_digit(c)) {
                        pos = sp_end + 1;
                    } else {
                        pos = sp_end + 1;
                        while (pos < len && ptr[pos] != ' ' && ptr[pos] != '\n' && !is_ascii_alnum(ptr[pos])) {
                            ++pos;
                        }
                    }
                }
            }
            encode_piece_cached(ptr + start, pos - start, fast_l2, cache, tmp_ids, out);
        }
    }

    inline void encode_space_nl_doc(
        const uint8_t* ptr, size_t len, bool ascii_subsplit, FastShortCache& fast_l2, PieceCache& cache,
        std::vector<int32_t>& tmp_ids, std::vector<int32_t>& out
    ) const {
        size_t pos = 0;
        while (pos < len) {
            size_t start = pos;
            if (ptr[pos] == '\n') {
                while (pos < len && ptr[pos] == '\n') ++pos;
                encode_piece_cached(ptr + start, pos - start, fast_l2, cache, tmp_ids, out);
                continue;
            }
            size_t sp_end = pos;
            while (sp_end < len && ptr[sp_end] == ' ') ++sp_end;
            if (sp_end == len || ptr[sp_end] == '\n') {
                pos = sp_end;
                encode_piece_cached(ptr + start, pos - start, fast_l2, cache, tmp_ids, out);
                continue;
            }
            pos = sp_end;
            bool pure_ascii = true;
            bool has_angle_or_bracket = false;
            while (pos < len && ptr[pos] != ' ' && ptr[pos] != '\n') {
                uint8_t c = ptr[pos++];
                if (c & 0x80) pure_ascii = false;
                else if (c == '<' || c == '[') has_angle_or_bracket = true;
            }
            if (ascii_subsplit && pure_ascii && !has_angle_or_bracket) {
                encode_space_nl_subpiece_ascii(ptr + start, pos - start, fast_l2, cache, tmp_ids, out);
            } else {
                encode_piece_cached(ptr + start, pos - start, fast_l2, cache, tmp_ids, out);
            }
        }
    }
};

// ---------------------------------------------------------------------------
// Zero-copy Arrow chunked string view
// ---------------------------------------------------------------------------

struct ArrowStringChunk {
    const uint8_t* validity;
    const void* offsets;
    const uint8_t* data;
    int64_t offset;
    int64_t length;
    int8_t is_large;
};

struct ChunkedStringAccessor {
    std::vector<ArrowStringChunk> chunks;
    std::vector<int64_t> chunk_ends;
    int64_t total_physical_rows = 0;

    void init(const ArrowStringChunk* in_chunks, int32_t n_chunks) {
        chunks.assign(in_chunks, in_chunks + n_chunks);
        chunk_ends.resize(n_chunks);
        int64_t acc = 0;
        for (int32_t i = 0; i < n_chunks; ++i) {
            acc += chunks[i].length;
            chunk_ends[i] = acc;
        }
        total_physical_rows = acc;
    }

    inline bool get_row(int64_t phys_idx, const uint8_t*& out_ptr, size_t& out_len) const noexcept {
        size_t ci = 0;
        int64_t local_idx = phys_idx;
        if (chunks.size() > 1) {
            auto it = std::upper_bound(chunk_ends.begin(), chunk_ends.end(), phys_idx);
            ci = static_cast<size_t>(it - chunk_ends.begin());
            local_idx = (ci == 0) ? phys_idx : (phys_idx - chunk_ends[ci - 1]);
        }
        const ArrowStringChunk& ch = chunks[ci];
        int64_t raw_i = local_idx + ch.offset;
        if (ch.validity != nullptr) {
            if (((ch.validity[raw_i >> 3] >> (raw_i & 7)) & 1) == 0) {
                out_ptr = nullptr;
                out_len = 0;
                return false;
            }
        }
        int64_t s, e;
        if (ch.is_large) {
            const auto* offs = static_cast<const int64_t*>(ch.offsets);
            s = offs[raw_i];
            e = offs[raw_i + 1];
        } else {
            const auto* offs = static_cast<const int32_t*>(ch.offsets);
            s = offs[raw_i];
            e = offs[raw_i + 1];
        }
        out_ptr = ch.data + s;
        out_len = static_cast<size_t>(e - s);
        return true;
    }
};

struct TextSeg {
    bool is_ascii;
    size_t start;
    size_t end;
};

inline void split_non_ascii_segments(
    const uint8_t* data, size_t len, std::vector<std::pair<size_t, size_t>>& bad, std::vector<TextSeg>& segs
) {
    bad.clear();
    segs.clear();
    size_t i = 0;
    while (i < len) {
        if ((data[i] & 0x80) == 0) {
            ++i;
            continue;
        }
        size_t na_start = i;
        while (i < len && (data[i] & 0x80) != 0) ++i;
        size_t na_end = i;

        size_t left = 0;
        for (size_t p = na_start; p-- > 0;) {
            if (data[p] == ' ' && p >= 1 && p + 1 < len && is_ascii_alpha(data[p - 1]) && is_ascii_alpha(data[p + 1])) {
                left = p;
                break;
            }
        }
        size_t right = len;
        for (size_t p = na_end; p + 1 < len; ++p) {
            if (data[p] == ' ' && p >= 1 && is_ascii_alpha(data[p - 1]) && is_ascii_alpha(data[p + 1])) {
                right = p;
                break;
            }
        }
        if (!bad.empty() && left <= bad.back().second) {
            if (right > bad.back().second) bad.back().second = right;
        } else {
            bad.emplace_back(left, right);
        }
    }
    size_t cursor = 0;
    for (const auto& b : bad) {
        if (cursor < b.first) segs.push_back(TextSeg{true, cursor, b.first});
        segs.push_back(TextSeg{false, b.first, b.second});
        cursor = b.second;
    }
    if (cursor < len) segs.push_back(TextSeg{true, cursor, len});
}

// ---------------------------------------------------------------------------
// Two-stage parallel tokenization job state
// ---------------------------------------------------------------------------

struct ThreadScanResult {
    std::vector<int32_t> tokens;
    std::vector<uint64_t> doc_ends;
    std::vector<uint8_t> fb_bytes;
    std::vector<uint64_t> fb_ends;
    bool has_fallbacks = false;
};

struct TokenizeSession {
    std::vector<ThreadScanResult> workers;
    std::vector<uint8_t> uniq_fb_bytes;
    std::vector<uint64_t> uniq_fb_offsets;
    std::vector<std::vector<uint32_t>> worker_fb_map;
    struct OutBatch {
        std::vector<int32_t> values;
        std::vector<int32_t> offsets;
    };
    std::vector<OutBatch> out_batches;
    int32_t num_threads = 1;
};

template <int Mode>
void run_scan_worker(
    const NativeTokenizer& tok,
    const ChunkedStringAccessor& acc,
    const int64_t* indices,
    int64_t row_begin,
    int64_t row_end,
    ThreadScanResult& res
) {
    FastShortCache fast_l2;
    fast_l2.init();
    PieceCache cache;
    cache.init(131072);
    std::vector<int32_t> tmp_ids;
    tmp_ids.reserve(64);
    std::vector<std::pair<size_t, size_t>> bad_buf;
    std::vector<TextSeg> seg_buf;

    res.doc_ends.reserve(static_cast<size_t>(row_end - row_begin));
    res.tokens.reserve(static_cast<size_t>(row_end - row_begin) * 256);

    auto push_fb = [&](const uint8_t* ptr, size_t len) {
        int32_t local_id = static_cast<int32_t>(res.fb_ends.size());
        res.fb_bytes.insert(res.fb_bytes.end(), ptr, ptr + len);
        res.fb_ends.push_back(res.fb_bytes.size());
        res.tokens.push_back(-1 - local_id);
        res.has_fallbacks = true;
    };

    for (int64_t r = row_begin; r < row_end; ++r) {
        int64_t phys = indices ? indices[r] : r;
        const uint8_t* ptr = nullptr;
        size_t len = 0;
        if (!acc.get_row(phys, ptr, len) || len == 0) continue;

        bool guard_hit = false;
        bool pure_ascii = false;
        tok.guard.scan_guard_and_ascii(ptr, len, guard_hit, pure_ascii);
        if (guard_hit) {
            push_fb(ptr, len);
            res.doc_ends.push_back(res.tokens.size());
            continue;
        }

        if constexpr (Mode == PRETOK_SPACE_NL || Mode == PRETOK_SPACE_NL_ASCII) {
            tok.encode_space_nl_doc(ptr, len, Mode == PRETOK_SPACE_NL_ASCII, fast_l2, cache, tmp_ids, res.tokens);
        } else {
            if (pure_ascii) {
                tok.encode_ascii_span<Mode>(ptr, len, fast_l2, cache, tmp_ids, res.tokens);
            } else if (tok.fallback_non_ascii) {
                push_fb(ptr, len);
            } else if (is_native_unicode_safe(ptr, len, tok.has_nfc)) {
                tok.encode_unicode_span<Mode>(ptr, len, fast_l2, cache, tmp_ids, res.tokens);
            } else {
                split_non_ascii_segments(ptr, len, bad_buf, seg_buf);
                for (const auto& seg : seg_buf) {
                    const uint8_t* sp = ptr + seg.start;
                    size_t slen = seg.end - seg.start;
                    if (seg.is_ascii) {
                        tok.encode_ascii_span<Mode>(sp, slen, fast_l2, cache, tmp_ids, res.tokens);
                    } else if (is_native_unicode_safe(sp, slen, tok.has_nfc)) {
                        tok.encode_unicode_span<Mode>(sp, slen, fast_l2, cache, tmp_ids, res.tokens);
                    } else {
                        push_fb(sp, slen);
                    }
                }
            }
        }
        res.doc_ends.push_back(res.tokens.size());
    }
}

// ---------------------------------------------------------------------------
// Exact TRL-compatible BFD / BFD-Split / Wrapped Sequence Packer
// ---------------------------------------------------------------------------

struct ArrowListColumnView {
    const void* offsets;
    const uint8_t* values;
    int64_t offset;
    int64_t length;
    int8_t is_large;
    int8_t elem_size;
};

struct PackSession {
    struct OutBatch {
        std::vector<std::vector<uint8_t>> col_values;
        std::vector<int32_t> row_offsets;
        std::vector<int32_t> seq_lengths;
        std::vector<int32_t> seq_len_offsets;
    };
    std::vector<OutBatch> batches;
};

struct SegmentTree {
    int32_t tree_size = 1;
    std::vector<int32_t> tree;

    void init(int32_t maxval) {
        int32_t sz = 1;
        while (sz < maxval) sz <<= 1;
        tree_size = sz;
        tree.assign(static_cast<size_t>(2 * sz), 0);
    }

    inline void add(int32_t val) noexcept {
        int32_t i = tree_size + val - 1;
        tree[i] = val;
        while (i > 1) {
            i >>= 1;
            int32_t l = tree[i << 1];
            int32_t r = tree[(i << 1) + 1];
            tree[i] = (l >= r) ? l : r;
        }
    }

    inline void remove(int32_t val) noexcept {
        int32_t i = tree_size + val - 1;
        tree[i] = 0;
        while (i > 1) {
            i >>= 1;
            int32_t l = tree[i << 1];
            int32_t r = tree[(i << 1) + 1];
            tree[i] = (l >= r) ? l : r;
        }
    }

    inline int32_t search(int32_t val) const noexcept {
        int32_t i = 1;
        while (i < tree_size) {
            if (tree[i << 1] >= val) i = i << 1;
            else i = (i << 1) + 1;
        }
        return tree[i];
    }
};

struct Fragment {
    int64_t orig_row;
    int64_t elem_offset;
    int32_t len;
};

struct PackedChunkResult {
    std::vector<std::vector<uint8_t>> col_values;
    std::vector<int32_t> row_lengths;
    std::vector<int32_t> seq_lengths;
    std::vector<int32_t> seq_len_counts;
};

inline void get_list_span(
    const ArrowListColumnView* chunks, const int64_t* chunk_ends, int32_t n_chunks,
    int64_t phys_row, const uint8_t*& out_ptr, int64_t& out_len, int32_t& out_elem_size
) noexcept {
    int32_t ci = 0;
    int64_t local_row = phys_row;
    if (n_chunks > 1) {
        const int64_t* it = std::upper_bound(chunk_ends, chunk_ends + n_chunks, phys_row);
        ci = static_cast<int32_t>(it - chunk_ends);
        local_row = (ci == 0) ? phys_row : (phys_row - chunk_ends[ci - 1]);
    }
    const ArrowListColumnView& ch = chunks[ci];
    int64_t raw_i = local_row + ch.offset;
    int64_t s, e;
    if (ch.is_large) {
        const auto* offs = static_cast<const int64_t*>(ch.offsets);
        s = offs[raw_i];
        e = offs[raw_i + 1];
    } else {
        const auto* offs = static_cast<const int32_t*>(ch.offsets);
        s = offs[raw_i];
        e = offs[raw_i + 1];
    }
    out_elem_size = ch.elem_size;
    out_ptr = ch.values + s * ch.elem_size;
    out_len = e - s;
}

void pack_one_batch_bfd(
    const std::vector<std::vector<ArrowListColumnView>>& cols,
    const std::vector<std::vector<int64_t>>& col_ends,
    const int64_t* indices,
    int64_t start_row,
    int64_t end_row,
    int32_t seq_length,
    bool split_overflow,
    SegmentTree& st,
    std::vector<int32_t>& space_head,
    std::vector<int32_t>& space_tail,
    std::vector<int32_t>& count_by_len,
    std::vector<int32_t>& pos_by_len,
    PackedChunkResult& out
) {
    const size_t n_cols = cols.size();
    std::vector<Fragment> frags;
    frags.reserve(static_cast<size_t>(end_row - start_row));

    for (int64_t r = start_row; r < end_row; ++r) {
        int64_t phys = indices ? indices[r] : r;
        const uint8_t* ptr = nullptr;
        int64_t len = 0;
        int32_t esz = 0;
        get_list_span(cols[0].data(), col_ends[0].data(), static_cast<int32_t>(cols[0].size()), phys, ptr, len, esz);
        if (len <= 0) continue;
        if (!split_overflow) {
            int32_t clen = static_cast<int32_t>(std::min<int64_t>(len, seq_length));
            frags.push_back(Fragment{phys, 0, clen});
        } else {
            for (int64_t off = 0; off < len; off += seq_length) {
                int32_t clen = static_cast<int32_t>(std::min<int64_t>(len - off, seq_length));
                frags.push_back(Fragment{phys, off, clen});
            }
        }
    }

    const size_t n_frags = frags.size();
    if (n_frags == 0) return;

    std::fill(count_by_len.begin(), count_by_len.end(), 0);
    for (size_t i = 0; i < n_frags; ++i) ++count_by_len[frags[i].len];
    int32_t acc = 0;
    for (int32_t L = seq_length; L >= 1; --L) {
        pos_by_len[L] = acc;
        acc += count_by_len[L];
    }
    std::vector<int32_t> order(n_frags);
    for (size_t i = 0; i < n_frags; ++i) {
        order[pos_by_len[frags[i].len]++] = static_cast<int32_t>(i);
    }

    std::fill(st.tree.begin(), st.tree.end(), 0);
    st.add(seq_length);
    std::fill(space_head.begin(), space_head.end(), -1);
    std::fill(space_tail.begin(), space_tail.end(), -1);

    std::vector<int32_t> bin_next_in_space;
    bin_next_in_space.reserve(n_frags);
    std::vector<int32_t> bin_len;
    bin_len.reserve(n_frags);
    std::vector<int32_t> bin_frag_head;
    bin_frag_head.reserve(n_frags);
    std::vector<int32_t> bin_frag_tail;
    bin_frag_tail.reserve(n_frags);
    std::vector<int32_t> bin_frag_count;
    bin_frag_count.reserve(n_frags);
    std::vector<int32_t> frag_next(n_frags, -1);

    for (size_t oi = 0; oi < n_frags; ++oi) {
        int32_t fidx = order[oi];
        int32_t flen = frags[fidx].len;
        int32_t space = st.search(flen);
        int32_t b = -1;
        if (space < seq_length) {
            b = space_head[space];
            int32_t nxt = bin_next_in_space[b];
            space_head[space] = nxt;
            if (nxt < 0) {
                space_tail[space] = -1;
                st.remove(space);
            }
        } else {
            b = static_cast<int32_t>(bin_len.size());
            bin_len.push_back(0);
            bin_frag_head.push_back(-1);
            bin_frag_tail.push_back(-1);
            bin_frag_count.push_back(0);
            bin_next_in_space.push_back(-1);
        }

        if (bin_frag_tail[b] < 0) {
            bin_frag_head[b] = fidx;
            bin_frag_tail[b] = fidx;
        } else {
            frag_next[bin_frag_tail[b]] = fidx;
            bin_frag_tail[b] = fidx;
        }
        ++bin_frag_count[b];
        bin_len[b] += flen;

        int32_t rem = space - flen;
        bin_next_in_space[b] = -1;
        if (space_tail[rem] < 0) {
            space_head[rem] = b;
            space_tail[rem] = b;
            if (rem > 0) st.add(rem);
        } else {
            bin_next_in_space[space_tail[rem]] = b;
            space_tail[rem] = b;
        }
    }

    const size_t n_bins = bin_len.size();
    for (size_t b = 0; b < n_bins; ++b) {
        out.row_lengths.push_back(bin_len[b]);
        out.seq_len_counts.push_back(bin_frag_count[b]);
        for (int32_t fi = bin_frag_head[b]; fi >= 0; fi = frag_next[fi]) {
            const Fragment& f = frags[fi];
            out.seq_lengths.push_back(f.len);
            for (size_t c = 0; c < n_cols; ++c) {
                const uint8_t* ptr = nullptr;
                int64_t row_len = 0;
                int32_t esz = 0;
                get_list_span(
                    cols[c].data(), col_ends[c].data(), static_cast<int32_t>(cols[c].size()),
                    f.orig_row, ptr, row_len, esz
                );
                const uint8_t* src = ptr + f.elem_offset * esz;
                size_t nbytes = static_cast<size_t>(f.len) * static_cast<size_t>(esz);
                auto& dst = out.col_values[c];
                size_t old_sz = dst.size();
                dst.resize(old_sz + nbytes);
                std::memcpy(dst.data() + old_sz, src, nbytes);
            }
        }
    }
}

void pack_one_batch_wrapped(
    const std::vector<std::vector<ArrowListColumnView>>& cols,
    const std::vector<std::vector<int64_t>>& col_ends,
    const int64_t* indices,
    int64_t start_row,
    int64_t end_row,
    int32_t seq_length,
    PackedChunkResult& out
) {
    const size_t n_cols = cols.size();
    int64_t total = 0;
    std::vector<int64_t> doc_ends;
    doc_ends.reserve(static_cast<size_t>(end_row - start_row));

    for (int64_t r = start_row; r < end_row; ++r) {
        int64_t phys = indices ? indices[r] : r;
        const uint8_t* ptr = nullptr;
        int64_t len = 0;
        int32_t esz = 0;
        get_list_span(cols[0].data(), col_ends[0].data(), static_cast<int32_t>(cols[0].size()), phys, ptr, len, esz);
        if (len <= 0) continue;
        total += len;
        doc_ends.push_back(total);
        for (size_t c = 0; c < n_cols; ++c) {
            get_list_span(cols[c].data(), col_ends[c].data(), static_cast<int32_t>(cols[c].size()), phys, ptr, len, esz);
            size_t nbytes = static_cast<size_t>(len) * static_cast<size_t>(esz);
            auto& dst = out.col_values[c];
            size_t old_sz = dst.size();
            dst.resize(old_sz + nbytes);
            std::memcpy(dst.data() + old_sz, ptr, nbytes);
        }
    }

    if (total == 0) return;

    int64_t n_chunks = (total + seq_length - 1) / seq_length;
    for (int64_t ch = 0; ch < n_chunks; ++ch) {
        int64_t cstart = ch * seq_length;
        int64_t cend = std::min(total, cstart + seq_length);
        out.row_lengths.push_back(static_cast<int32_t>(cend - cstart));
    }

    size_t di = 0;
    int64_t cur = 0;
    for (int64_t ch = 0; ch < n_chunks; ++ch) {
        int64_t cend = std::min(total, (ch + 1) * seq_length);
        int32_t piece_count = 0;
        while (cur < cend) {
            while (di < doc_ends.size() && doc_ends[di] <= cur) ++di;
            int64_t next_cut = cend;
            if (di < doc_ends.size() && doc_ends[di] < next_cut) next_cut = doc_ends[di];
            out.seq_lengths.push_back(static_cast<int32_t>(next_cut - cur));
            ++piece_count;
            cur = next_cut;
        }
        out.seq_len_counts.push_back(piece_count);
    }
}

}  // namespace

// ---------------------------------------------------------------------------
// C ABI exported for Python ctypes
// ---------------------------------------------------------------------------

extern "C" {

void halo_init_unicode_table(const uint8_t* bmp_table_65536) {
    if (!bmp_table_65536) return;
    std::memcpy(g_bmp_cat, bmp_table_65536, 65536);
    g_bmp_initialized = true;
}

void* halo_tok_create_from_bytes(
    const uint8_t* json_data,
    uint64_t json_len,
    int32_t is_byte_level,
    int32_t ignore_merges,
    int32_t byte_fallback,
    int32_t pretok_mode,
    int32_t has_nfc,
    int32_t fallback_non_ascii,
    const char* const* guard_strs,
    const uint32_t* guard_lens,
    uint32_t n_guards,
    int32_t auto_space_nl_analysis,
    int32_t num_threads,
    int32_t* out_resolved_mode
) {
    auto tok = std::make_unique<NativeTokenizer>();
    bool ascii_subsplit = true;
    if (!tok->load_json(
            json_data, static_cast<size_t>(json_len),
            is_byte_level != 0, ignore_merges != 0, byte_fallback != 0,
            pretok_mode, has_nfc != 0, fallback_non_ascii != 0,
            guard_strs, guard_lens, n_guards,
            auto_space_nl_analysis != 0, num_threads, ascii_subsplit)) {
        return nullptr;
    }
    if (out_resolved_mode) *out_resolved_mode = tok->pretok_mode;
    return tok.release();
}

void* halo_tok_create_from_file(
    const char* path,
    int32_t is_byte_level,
    int32_t ignore_merges,
    int32_t byte_fallback,
    int32_t pretok_mode,
    int32_t has_nfc,
    int32_t fallback_non_ascii,
    const char* const* guard_strs,
    const uint32_t* guard_lens,
    uint32_t n_guards,
    int32_t auto_space_nl_analysis,
    int32_t num_threads,
    int32_t* out_resolved_mode
) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) return nullptr;
    std::streamsize sz = ifs.tellg();
    if (sz <= 0) return nullptr;
    ifs.seekg(0, std::ios::beg);
    std::vector<uint8_t> buf(static_cast<size_t>(sz));
    if (!ifs.read(reinterpret_cast<char*>(buf.data()), sz)) return nullptr;
    return halo_tok_create_from_bytes(
        buf.data(), static_cast<uint64_t>(buf.size()),
        is_byte_level, ignore_merges, byte_fallback, pretok_mode,
        has_nfc, fallback_non_ascii, guard_strs, guard_lens, n_guards,
        auto_space_nl_analysis, num_threads, out_resolved_mode
    );
}

void halo_tok_destroy(void* handle) {
    delete static_cast<NativeTokenizer*>(handle);
}

void* halo_tok_scan_arrow(
    void* tok_handle,
    const ArrowStringChunk* chunks,
    int32_t n_chunks,
    const int64_t* indices,
    int64_t logical_rows,
    int32_t num_threads,
    uint64_t* out_n_uniq_fb,
    const uint8_t** out_fb_bytes,
    uint64_t* out_fb_bytes_len,
    const uint64_t** out_fb_offsets
) {
    const auto* tok = static_cast<const NativeTokenizer*>(tok_handle);
    if (!tok || !tok->ready || logical_rows < 0) return nullptr;

    ChunkedStringAccessor acc;
    acc.init(chunks, n_chunks);

    auto sess = std::make_unique<TokenizeSession>();
    int32_t n_thr = std::max<int32_t>(1, std::min<int32_t>(num_threads, static_cast<int32_t>(logical_rows)));
    if (logical_rows == 0) n_thr = 1;
    sess->num_threads = n_thr;
    sess->workers.resize(static_cast<size_t>(n_thr));

    std::vector<int64_t> bounds(static_cast<size_t>(n_thr + 1), 0);
    bounds[static_cast<size_t>(n_thr)] = logical_rows;
    if (n_thr > 1 && logical_rows > 0) {
        std::vector<uint64_t> cum_bytes(static_cast<size_t>(logical_rows), 0);
        uint64_t total_b = 0;
        for (int64_t r = 0; r < logical_rows; ++r) {
            int64_t phys = indices ? indices[r] : r;
            const uint8_t* ptr = nullptr;
            size_t len = 0;
            acc.get_row(phys, ptr, len);
            total_b += len;
            cum_bytes[static_cast<size_t>(r)] = total_b;
        }
        if (total_b > 0) {
            for (int32_t t = 1; t < n_thr; ++t) {
                uint64_t target = (total_b * static_cast<uint64_t>(t)) / static_cast<uint64_t>(n_thr);
                auto it = std::upper_bound(cum_bytes.begin(), cum_bytes.end(), target);
                bounds[static_cast<size_t>(t)] = static_cast<int64_t>(it - cum_bytes.begin());
            }
        } else {
            for (int32_t t = 1; t < n_thr; ++t) {
                bounds[static_cast<size_t>(t)] = (logical_rows * t) / n_thr;
            }
        }
    }

    auto dispatch = [&](int32_t t) {
        int64_t rb = bounds[static_cast<size_t>(t)];
        int64_t re = bounds[static_cast<size_t>(t + 1)];
        if (rb >= re) return;
        switch (tok->pretok_mode) {
            case PRETOK_O200K:
                run_scan_worker<PRETOK_O200K>(*tok, acc, indices, rb, re, sess->workers[t]);
                break;
            case PRETOK_TEKKEN:
                run_scan_worker<PRETOK_TEKKEN>(*tok, acc, indices, rb, re, sess->workers[t]);
                break;
            case PRETOK_QWEN2:
                run_scan_worker<PRETOK_QWEN2>(*tok, acc, indices, rb, re, sess->workers[t]);
                break;
            case PRETOK_CL100K:
                run_scan_worker<PRETOK_CL100K>(*tok, acc, indices, rb, re, sess->workers[t]);
                break;
            case PRETOK_SPACE_NL:
                run_scan_worker<PRETOK_SPACE_NL>(*tok, acc, indices, rb, re, sess->workers[t]);
                break;
            case PRETOK_SPACE_NL_ASCII:
                run_scan_worker<PRETOK_SPACE_NL_ASCII>(*tok, acc, indices, rb, re, sess->workers[t]);
                break;
            default:
                break;
        }
    };

    if (n_thr == 1) {
        dispatch(0);
    } else {
        std::vector<std::thread> threads;
        threads.reserve(static_cast<size_t>(n_thr));
        for (int32_t t = 0; t < n_thr; ++t) threads.emplace_back(dispatch, t);
        for (auto& th : threads) th.join();
    }

    size_t total_fb = 0;
    size_t total_fb_bytes = 0;
    for (const auto& w : sess->workers) {
        total_fb += w.fb_ends.size();
        total_fb_bytes += w.fb_bytes.size();
    }

    sess->uniq_fb_offsets.push_back(0);
    if (total_fb > 0) {
        BytesIdMap fb_dedup;
        fb_dedup.init(std::min<size_t>(total_fb, 1 << 20), std::min<size_t>(total_fb_bytes, 64 << 20));
        sess->uniq_fb_bytes.reserve(total_fb_bytes);
        sess->uniq_fb_offsets.reserve(total_fb + 1);
        sess->worker_fb_map.resize(static_cast<size_t>(n_thr));

        int32_t next_id = 0;
        for (int32_t t = 0; t < n_thr; ++t) {
            const auto& w = sess->workers[t];
            auto& fmap = sess->worker_fb_map[t];
            fmap.resize(w.fb_ends.size());
            uint64_t prev = 0;
            for (size_t i = 0; i < w.fb_ends.size(); ++i) {
                uint64_t end_off = w.fb_ends[i];
                const uint8_t* sp = w.fb_bytes.data() + prev;
                size_t slen = static_cast<size_t>(end_off - prev);
                prev = end_off;

                int32_t existing = fb_dedup.find(sp, slen);
                if (existing >= 0) {
                    fmap[i] = static_cast<uint32_t>(existing);
                } else {
                    int32_t uid = next_id++;
                    fb_dedup.insert_if_absent(sp, slen, uid);
                    sess->uniq_fb_bytes.insert(sess->uniq_fb_bytes.end(), sp, sp + slen);
                    sess->uniq_fb_offsets.push_back(sess->uniq_fb_bytes.size());
                    fmap[i] = static_cast<uint32_t>(uid);
                }
            }
        }
    }

    uint64_t n_uniq = sess->uniq_fb_offsets.size() - 1;
    *out_n_uniq_fb = n_uniq;
    *out_fb_bytes = sess->uniq_fb_bytes.data();
    *out_fb_bytes_len = sess->uniq_fb_bytes.size();
    *out_fb_offsets = sess->uniq_fb_offsets.data();
    return sess.release();
}

int32_t halo_tok_materialize(
    void* sess_handle,
    const int32_t* fb_ids,
    const uint64_t* fb_id_offsets,
    int32_t cap_tokens,
    int32_t append_eos,
    int32_t eos_id,
    int64_t max_batch_tokens,
    int32_t* out_n_batches
) {
    auto* sess = static_cast<TokenizeSession*>(sess_handle);
    if (!sess) return -1;
    const int32_t n_thr = sess->num_threads;

    // Fast single-copy path: compute exact final token & row counts per worker WITHOUT intermediate copy!
    std::vector<uint64_t> w_tok_counts(static_cast<size_t>(n_thr), 0);
    std::vector<uint64_t> w_row_counts(static_cast<size_t>(n_thr), 0);

    auto count_worker = [&](int32_t t) {
        const auto& w = sess->workers[t];
        if (w.doc_ends.empty()) return;
        if (!w.has_fallbacks && cap_tokens < 0 && append_eos) {
            w_tok_counts[t] = w.tokens.size() + w.doc_ends.size();
            w_row_counts[t] = w.doc_ends.size();
            return;
        }
        const auto* fmap = w.has_fallbacks ? sess->worker_fb_map[t].data() : nullptr;
        uint64_t toks = 0;
        uint64_t rows = 0;
        uint64_t prev = 0;
        for (uint64_t end_off : w.doc_ends) {
            uint64_t dlen = 0;
            if (!w.has_fallbacks) {
                dlen = end_off - prev;
            } else {
                for (uint64_t i = prev; i < end_off; ++i) {
                    int32_t v = w.tokens[i];
                    if (v >= 0) {
                        ++dlen;
                    } else {
                        uint32_t uid = fmap[static_cast<uint32_t>(-1 - v)];
                        dlen += (fb_id_offsets[uid + 1] - fb_id_offsets[uid]);
                    }
                }
            }
            prev = end_off;
            if (cap_tokens >= 0 && dlen > static_cast<uint64_t>(cap_tokens)) {
                dlen = static_cast<uint64_t>(cap_tokens);
            }
            if (append_eos) ++dlen;
            if (dlen > 0) {
                toks += dlen;
                ++rows;
            }
        }
        w_tok_counts[t] = toks;
        w_row_counts[t] = rows;
    };

    if (n_thr == 1) {
        count_worker(0);
    } else {
        std::vector<std::thread> threads;
        threads.reserve(static_cast<size_t>(n_thr));
        for (int32_t t = 0; t < n_thr; ++t) threads.emplace_back(count_worker, t);
        for (auto& th : threads) th.join();
    }

    uint64_t grand_tokens = 0;
    uint64_t grand_rows = 0;
    std::vector<uint64_t> tok_starts(static_cast<size_t>(n_thr), 0);
    std::vector<uint64_t> row_starts(static_cast<size_t>(n_thr), 0);
    for (int32_t t = 0; t < n_thr; ++t) {
        tok_starts[t] = grand_tokens;
        row_starts[t] = grand_rows;
        grand_tokens += w_tok_counts[t];
        grand_rows += w_row_counts[t];
    }

    sess->out_batches.clear();
    if (grand_rows == 0) {
        sess->workers.clear();
        sess->worker_fb_map.clear();
        *out_n_batches = 0;
        return 0;
    }

    if (grand_tokens <= static_cast<uint64_t>(max_batch_tokens)) {
        // Single-copy parallel scatter directly into final Arrow buffers!
        TokenizeSession::OutBatch batch;
        batch.values.resize(grand_tokens);
        batch.offsets.resize(grand_rows + 1);
        batch.offsets[0] = 0;

        auto scatter_worker = [&](int32_t t) {
            const auto& w = sess->workers[t];
            if (w_row_counts[t] == 0) return;
            int32_t* dst_v = batch.values.data() + tok_starts[t];
            int32_t* dst_o = batch.offsets.data() + row_starts[t] + 1;
            int32_t cur_off = static_cast<int32_t>(tok_starts[t]);
            size_t out_row = 0;

            if (!w.has_fallbacks && cap_tokens < 0) {
                uint64_t prev = 0;
                for (uint64_t end_off : w.doc_ends) {
                    size_t n = static_cast<size_t>(end_off - prev);
                    if (n == 0 && !append_eos) {
                        prev = end_off;
                        continue;
                    }
                    if (n > 0) {
                        std::memcpy(dst_v, w.tokens.data() + prev, n * sizeof(int32_t));
                        dst_v += n;
                        cur_off += static_cast<int32_t>(n);
                    }
                    if (append_eos) {
                        *dst_v++ = eos_id;
                        ++cur_off;
                    }
                    dst_o[out_row++] = cur_off;
                    prev = end_off;
                }
                return;
            }

            const auto* fmap = w.has_fallbacks ? sess->worker_fb_map[t].data() : nullptr;
            uint64_t prev = 0;
            for (uint64_t end_off : w.doc_ends) {
                int32_t* row_start_v = dst_v;
                size_t written = 0;
                for (uint64_t i = prev; i < end_off; ++i) {
                    int32_t v = w.tokens[i];
                    if (v >= 0) {
                        if (cap_tokens < 0 || written < static_cast<size_t>(cap_tokens)) {
                            *dst_v++ = v;
                            ++written;
                        }
                    } else {
                        uint32_t uid = fmap[static_cast<uint32_t>(-1 - v)];
                        uint64_t fs = fb_id_offsets[uid];
                        size_t flen = static_cast<size_t>(fb_id_offsets[uid + 1] - fs);
                        if (cap_tokens >= 0) {
                            if (written >= static_cast<size_t>(cap_tokens)) continue;
                            flen = std::min(flen, static_cast<size_t>(cap_tokens) - written);
                        }
                        if (flen > 0) {
                            std::memcpy(dst_v, fb_ids + fs, flen * sizeof(int32_t));
                            dst_v += flen;
                            written += flen;
                        }
                    }
                }
                prev = end_off;
                if (append_eos) {
                    *dst_v++ = eos_id;
                    ++written;
                }
                if (written > 0) {
                    cur_off += static_cast<int32_t>(dst_v - row_start_v);
                    dst_o[out_row++] = cur_off;
                }
            }
        };

        if (n_thr == 1) {
            scatter_worker(0);
        } else {
            std::vector<std::thread> threads;
            threads.reserve(static_cast<size_t>(n_thr));
            for (int32_t t = 0; t < n_thr; ++t) threads.emplace_back(scatter_worker, t);
            for (auto& th : threads) th.join();
        }
        sess->out_batches.push_back(std::move(batch));
    } else {
        // Multi-batch split when total tokens exceed max_batch_tokens (~1.5B tokens).
        TokenizeSession::OutBatch cur;
        cur.offsets.push_back(0);
        int64_t cur_pos = 0;
        std::vector<int32_t> row_tmp;
        for (int32_t t = 0; t < n_thr; ++t) {
            const auto& w = sess->workers[t];
            const auto* fmap = w.has_fallbacks ? sess->worker_fb_map[t].data() : nullptr;
            uint64_t prev = 0;
            for (uint64_t end_off : w.doc_ends) {
                row_tmp.clear();
                for (uint64_t i = prev; i < end_off; ++i) {
                    int32_t v = w.tokens[i];
                    if (v >= 0) {
                        if (cap_tokens < 0 || row_tmp.size() < static_cast<size_t>(cap_tokens)) row_tmp.push_back(v);
                    } else {
                        uint32_t uid = fmap[static_cast<uint32_t>(-1 - v)];
                        uint64_t fs = fb_id_offsets[uid];
                        size_t flen = static_cast<size_t>(fb_id_offsets[uid + 1] - fs);
                        if (cap_tokens >= 0) {
                            if (row_tmp.size() >= static_cast<size_t>(cap_tokens)) continue;
                            flen = std::min(flen, static_cast<size_t>(cap_tokens) - row_tmp.size());
                        }
                        if (flen > 0) row_tmp.insert(row_tmp.end(), fb_ids + fs, fb_ids + fs + flen);
                    }
                }
                prev = end_off;
                if (append_eos) row_tmp.push_back(eos_id);
                if (row_tmp.empty()) continue;
                int32_t rlen = static_cast<int32_t>(row_tmp.size());
                if (cur_pos + rlen > max_batch_tokens && cur_pos > 0) {
                    sess->out_batches.push_back(std::move(cur));
                    cur = TokenizeSession::OutBatch{};
                    cur.offsets.push_back(0);
                    cur_pos = 0;
                }
                cur.values.insert(cur.values.end(), row_tmp.begin(), row_tmp.end());
                cur_pos += rlen;
                cur.offsets.push_back(static_cast<int32_t>(cur_pos));
            }
        }
        if (cur.offsets.size() > 1) sess->out_batches.push_back(std::move(cur));
    }

    sess->workers.clear();
    sess->workers.shrink_to_fit();
    sess->worker_fb_map.clear();

    *out_n_batches = static_cast<int32_t>(sess->out_batches.size());
    return 0;
}

void halo_tok_get_batch(
    void* sess_handle,
    int32_t batch_idx,
    const int32_t** out_values,
    uint64_t* out_n_values,
    const int32_t** out_offsets,
    uint64_t* out_n_rows
) {
    const auto* sess = static_cast<const TokenizeSession*>(sess_handle);
    const auto& b = sess->out_batches[static_cast<size_t>(batch_idx)];
    *out_values = b.values.data();
    *out_n_values = b.values.size();
    *out_offsets = b.offsets.data();
    *out_n_rows = b.offsets.size() - 1;
}

void halo_tok_session_destroy(void* sess_handle) {
    delete static_cast<TokenizeSession*>(sess_handle);
}

// ---------------------------------------------------------------------------
// Native Multi-Threaded BFD / BFD-Split / Wrapped Sequence Packer C ABI
// ---------------------------------------------------------------------------

void* halo_pack_arrow(
    const ArrowListColumnView* flat_chunks,
    const int32_t* chunks_per_col,
    int32_t n_cols,
    const int64_t* indices,
    int64_t logical_rows,
    int32_t seq_length,
    int32_t batch_rows,
    int32_t strategy,
    int32_t num_threads,
    int64_t max_batch_tokens,
    int32_t* out_n_batches
) {
    if (n_cols <= 0 || seq_length <= 0 || batch_rows <= 0 || logical_rows < 0) return nullptr;

    std::vector<std::vector<ArrowListColumnView>> cols(static_cast<size_t>(n_cols));
    std::vector<std::vector<int64_t>> col_ends(static_cast<size_t>(n_cols));
    int32_t cpos = 0;
    for (int32_t c = 0; c < n_cols; ++c) {
        int32_t nc = chunks_per_col[c];
        cols[c].assign(flat_chunks + cpos, flat_chunks + cpos + nc);
        col_ends[c].resize(static_cast<size_t>(nc));
        int64_t acc = 0;
        for (int32_t i = 0; i < nc; ++i) {
            acc += cols[c][i].length;
            col_ends[c][i] = acc;
        }
        cpos += nc;
    }

    int64_t n_batches = (logical_rows + batch_rows - 1) / batch_rows;
    auto sess = std::make_unique<PackSession>();
    if (n_batches == 0) {
        *out_n_batches = 0;
        return sess.release();
    }

    int32_t n_thr = std::max<int32_t>(1, std::min<int32_t>(num_threads, static_cast<int32_t>(n_batches)));
    std::vector<PackedChunkResult> thread_res(static_cast<size_t>(n_thr));
    for (auto& tr : thread_res) tr.col_values.resize(static_cast<size_t>(n_cols));
    std::atomic<bool> length_mismatch{false};

    auto worker = [&](int32_t t) {
        int64_t b_start = (n_batches * t) / n_thr;
        int64_t b_end = (n_batches * (t + 1)) / n_thr;
        if (b_start >= b_end) return;

        if (n_cols > 1) {
            int64_t row_lo = b_start * batch_rows;
            int64_t row_hi = std::min(logical_rows, b_end * batch_rows);
            for (int64_t r = row_lo; r < row_hi; ++r) {
                int64_t phys = indices ? indices[r] : r;
                const uint8_t* p0 = nullptr;
                int64_t len0 = 0;
                int32_t esz = 0;
                get_list_span(cols[0].data(), col_ends[0].data(), static_cast<int32_t>(cols[0].size()), phys, p0, len0, esz);
                for (int32_t c = 1; c < n_cols; ++c) {
                    const uint8_t* pc = nullptr;
                    int64_t lenc = 0;
                    get_list_span(cols[c].data(), col_ends[c].data(), static_cast<int32_t>(cols[c].size()), phys, pc, lenc, esz);
                    if (lenc != len0) {
                        length_mismatch.store(true, std::memory_order_relaxed);
                        return;
                    }
                }
            }
        }

        auto& tr = thread_res[t];
        SegmentTree st;
        std::vector<int32_t> space_head, space_tail, count_by_len, pos_by_len;
        if (strategy == 0 || strategy == 1) {
            st.init(seq_length);
            space_head.resize(static_cast<size_t>(seq_length + 1), -1);
            space_tail.resize(static_cast<size_t>(seq_length + 1), -1);
            count_by_len.resize(static_cast<size_t>(seq_length + 1), 0);
            pos_by_len.resize(static_cast<size_t>(seq_length + 1), 0);
        }

        for (int64_t bi = b_start; bi < b_end; ++bi) {
            int64_t rs = bi * batch_rows;
            int64_t re = std::min(logical_rows, rs + batch_rows);
            if (strategy == 0 || strategy == 1) {
                pack_one_batch_bfd(
                    cols, col_ends, indices, rs, re, seq_length, strategy == 1,
                    st, space_head, space_tail, count_by_len, pos_by_len, tr
                );
            } else {
                pack_one_batch_wrapped(cols, col_ends, indices, rs, re, seq_length, tr);
            }
        }
    };

    if (n_thr == 1) {
        worker(0);
    } else {
        std::vector<std::thread> threads;
        threads.reserve(static_cast<size_t>(n_thr));
        for (int32_t t = 0; t < n_thr; ++t) threads.emplace_back(worker, t);
        for (auto& th : threads) th.join();
    }

    if (length_mismatch.load(std::memory_order_relaxed)) {
        return nullptr;
    }

    uint64_t grand_rows = 0;
    uint64_t grand_sl = 0;
    uint64_t grand_tokens = 0;
    int32_t esz0 = cols[0][0].elem_size;
    for (const auto& tr : thread_res) {
        grand_rows += tr.row_lengths.size();
        grand_sl += tr.seq_lengths.size();
        grand_tokens += tr.col_values[0].size() / static_cast<size_t>(esz0);
    }

    if (grand_rows == 0) {
        *out_n_batches = 0;
        return sess.release();
    }

    if (grand_tokens <= static_cast<uint64_t>(max_batch_tokens)) {
        PackSession::OutBatch out;
        out.col_values.resize(static_cast<size_t>(n_cols));
        for (int32_t c = 0; c < n_cols; ++c) {
            uint64_t tb = 0;
            for (const auto& tr : thread_res) tb += tr.col_values[c].size();
            out.col_values[c].resize(tb);
        }
        out.row_offsets.resize(grand_rows + 1);
        out.row_offsets[0] = 0;
        out.seq_lengths.resize(grand_sl);
        out.seq_len_offsets.resize(grand_rows + 1);
        out.seq_len_offsets[0] = 0;

        std::vector<uint64_t> row_starts(static_cast<size_t>(n_thr), 0);
        std::vector<uint64_t> tok_starts(static_cast<size_t>(n_thr), 0);
        std::vector<uint64_t> sl_starts(static_cast<size_t>(n_thr), 0);
        std::vector<std::vector<uint64_t>> col_byte_starts(
            static_cast<size_t>(n_cols), std::vector<uint64_t>(static_cast<size_t>(n_thr), 0)
        );

        uint64_t rc = 0, tc = 0, sc = 0;
        std::vector<uint64_t> cb(static_cast<size_t>(n_cols), 0);
        for (int32_t t = 0; t < n_thr; ++t) {
            row_starts[t] = rc;
            tok_starts[t] = tc;
            sl_starts[t] = sc;
            for (int32_t c = 0; c < n_cols; ++c) {
                col_byte_starts[c][t] = cb[c];
                cb[c] += thread_res[t].col_values[c].size();
            }
            rc += thread_res[t].row_lengths.size();
            tc += thread_res[t].col_values[0].size() / static_cast<size_t>(esz0);
            sc += thread_res[t].seq_lengths.size();
        }

        auto copy_t = [&](int32_t t) {
            const auto& tr = thread_res[t];
            if (tr.row_lengths.empty()) return;
            for (int32_t c = 0; c < n_cols; ++c) {
                if (!tr.col_values[c].empty()) {
                    std::memcpy(
                        out.col_values[c].data() + col_byte_starts[c][t],
                        tr.col_values[c].data(),
                        tr.col_values[c].size()
                    );
                }
            }
            if (!tr.seq_lengths.empty()) {
                std::memcpy(
                    out.seq_lengths.data() + sl_starts[t],
                    tr.seq_lengths.data(),
                    tr.seq_lengths.size() * sizeof(int32_t)
                );
            }
            int32_t cur_tok = static_cast<int32_t>(tok_starts[t]);
            int32_t cur_sl = static_cast<int32_t>(sl_starts[t]);
            int32_t* roff = out.row_offsets.data() + row_starts[t] + 1;
            int32_t* soff = out.seq_len_offsets.data() + row_starts[t] + 1;
            for (size_t i = 0; i < tr.row_lengths.size(); ++i) {
                cur_tok += tr.row_lengths[i];
                cur_sl += tr.seq_len_counts[i];
                roff[i] = cur_tok;
                soff[i] = cur_sl;
            }
        };

        if (n_thr == 1) {
            copy_t(0);
        } else {
            std::vector<std::thread> threads;
            threads.reserve(static_cast<size_t>(n_thr));
            for (int32_t t = 0; t < n_thr; ++t) threads.emplace_back(copy_t, t);
            for (auto& th : threads) th.join();
        }
        sess->batches.push_back(std::move(out));
    } else {
        PackSession::OutBatch cur;
        cur.col_values.resize(static_cast<size_t>(n_cols));
        cur.row_offsets.push_back(0);
        cur.seq_len_offsets.push_back(0);
        int64_t cur_tok = 0;
        int64_t cur_sl = 0;
        for (const auto& tr : thread_res) {
            size_t tpos = 0;
            size_t spos = 0;
            for (size_t i = 0; i < tr.row_lengths.size(); ++i) {
                int32_t rlen = tr.row_lengths[i];
                int32_t scnt = tr.seq_len_counts[i];
                if (cur_tok + rlen > max_batch_tokens && cur_tok > 0) {
                    sess->batches.push_back(std::move(cur));
                    cur = PackSession::OutBatch{};
                    cur.col_values.resize(static_cast<size_t>(n_cols));
                    cur.row_offsets.push_back(0);
                    cur.seq_len_offsets.push_back(0);
                    cur_tok = 0;
                    cur_sl = 0;
                }
                for (int32_t c = 0; c < n_cols; ++c) {
                    size_t esz = static_cast<size_t>(cols[c][0].elem_size);
                    size_t nb = static_cast<size_t>(rlen) * esz;
                    auto& dst = cur.col_values[c];
                    size_t old_sz = dst.size();
                    dst.resize(old_sz + nb);
                    std::memcpy(dst.data() + old_sz, tr.col_values[c].data() + tpos * esz, nb);
                }
                size_t old_sl = cur.seq_lengths.size();
                cur.seq_lengths.resize(old_sl + static_cast<size_t>(scnt));
                std::memcpy(
                    cur.seq_lengths.data() + old_sl,
                    tr.seq_lengths.data() + spos,
                    static_cast<size_t>(scnt) * sizeof(int32_t)
                );
                tpos += static_cast<size_t>(rlen);
                spos += static_cast<size_t>(scnt);
                cur_tok += rlen;
                cur_sl += scnt;
                cur.row_offsets.push_back(static_cast<int32_t>(cur_tok));
                cur.seq_len_offsets.push_back(static_cast<int32_t>(cur_sl));
            }
        }
        if (cur.row_offsets.size() > 1) sess->batches.push_back(std::move(cur));
    }

    *out_n_batches = static_cast<int32_t>(sess->batches.size());
    return sess.release();
}

void halo_pack_get_batch(
    void* sess_handle,
    int32_t batch_idx,
    int32_t col_idx,
    const uint8_t** out_col_bytes,
    uint64_t* out_col_nbytes,
    const int32_t** out_row_offsets,
    uint64_t* out_n_rows,
    const int32_t** out_seq_lengths,
    uint64_t* out_n_seq_lengths,
    const int32_t** out_seq_len_offsets
) {
    const auto* sess = static_cast<const PackSession*>(sess_handle);
    const auto& b = sess->batches[static_cast<size_t>(batch_idx)];
    *out_col_bytes = b.col_values[static_cast<size_t>(col_idx)].data();
    *out_col_nbytes = b.col_values[static_cast<size_t>(col_idx)].size();
    *out_row_offsets = b.row_offsets.data();
    *out_n_rows = b.row_offsets.size() - 1;
    *out_seq_lengths = b.seq_lengths.data();
    *out_n_seq_lengths = b.seq_lengths.size();
    *out_seq_len_offsets = b.seq_len_offsets.data();
}

void halo_pack_session_destroy(void* sess_handle) {
    delete static_cast<PackSession*>(sess_handle);
}

}  // extern "C"
