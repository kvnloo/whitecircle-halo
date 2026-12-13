/* Fast table-driven Snappy block decompressor for Parquet pages (compiled at -O1). */

#include "native_parquet_internal.h"

static const uint16_t kSnappyTable[256] = {
    0x0001U, 0x0104U, 0x0201U, 0x0401U, 0x0002U, 0x0105U, 0x0202U, 0x0402U,
    0x0003U, 0x0106U, 0x0203U, 0x0403U, 0x0004U, 0x0107U, 0x0204U, 0x0404U,
    0x0005U, 0x0108U, 0x0205U, 0x0405U, 0x0006U, 0x0109U, 0x0206U, 0x0406U,
    0x0007U, 0x010aU, 0x0207U, 0x0407U, 0x0008U, 0x010bU, 0x0208U, 0x0408U,
    0x0009U, 0x0904U, 0x0209U, 0x0409U, 0x000aU, 0x0905U, 0x020aU, 0x040aU,
    0x000bU, 0x0906U, 0x020bU, 0x040bU, 0x000cU, 0x0907U, 0x020cU, 0x040cU,
    0x000dU, 0x0908U, 0x020dU, 0x040dU, 0x000eU, 0x0909U, 0x020eU, 0x040eU,
    0x000fU, 0x090aU, 0x020fU, 0x040fU, 0x0010U, 0x090bU, 0x0210U, 0x0410U,
    0x0011U, 0x1104U, 0x0211U, 0x0411U, 0x0012U, 0x1105U, 0x0212U, 0x0412U,
    0x0013U, 0x1106U, 0x0213U, 0x0413U, 0x0014U, 0x1107U, 0x0214U, 0x0414U,
    0x0015U, 0x1108U, 0x0215U, 0x0415U, 0x0016U, 0x1109U, 0x0216U, 0x0416U,
    0x0017U, 0x110aU, 0x0217U, 0x0417U, 0x0018U, 0x110bU, 0x0218U, 0x0418U,
    0x0019U, 0x1904U, 0x0219U, 0x0419U, 0x001aU, 0x1905U, 0x021aU, 0x041aU,
    0x001bU, 0x1906U, 0x021bU, 0x041bU, 0x001cU, 0x1907U, 0x021cU, 0x041cU,
    0x001dU, 0x1908U, 0x021dU, 0x041dU, 0x001eU, 0x1909U, 0x021eU, 0x041eU,
    0x001fU, 0x190aU, 0x021fU, 0x041fU, 0x0020U, 0x190bU, 0x0220U, 0x0420U,
    0x0021U, 0x2104U, 0x0221U, 0x0421U, 0x0022U, 0x2105U, 0x0222U, 0x0422U,
    0x0023U, 0x2106U, 0x0223U, 0x0423U, 0x0024U, 0x2107U, 0x0224U, 0x0424U,
    0x0025U, 0x2108U, 0x0225U, 0x0425U, 0x0026U, 0x2109U, 0x0226U, 0x0426U,
    0x0027U, 0x210aU, 0x0227U, 0x0427U, 0x0028U, 0x210bU, 0x0228U, 0x0428U,
    0x0029U, 0x2904U, 0x0229U, 0x0429U, 0x002aU, 0x2905U, 0x022aU, 0x042aU,
    0x002bU, 0x2906U, 0x022bU, 0x042bU, 0x002cU, 0x2907U, 0x022cU, 0x042cU,
    0x002dU, 0x2908U, 0x022dU, 0x042dU, 0x002eU, 0x2909U, 0x022eU, 0x042eU,
    0x002fU, 0x290aU, 0x022fU, 0x042fU, 0x0030U, 0x290bU, 0x0230U, 0x0430U,
    0x0031U, 0x3104U, 0x0231U, 0x0431U, 0x0032U, 0x3105U, 0x0232U, 0x0432U,
    0x0033U, 0x3106U, 0x0233U, 0x0433U, 0x0034U, 0x3107U, 0x0234U, 0x0434U,
    0x0035U, 0x3108U, 0x0235U, 0x0435U, 0x0036U, 0x3109U, 0x0236U, 0x0436U,
    0x0037U, 0x310aU, 0x0237U, 0x0437U, 0x0038U, 0x310bU, 0x0238U, 0x0438U,
    0x0039U, 0x3904U, 0x0239U, 0x0439U, 0x003aU, 0x3905U, 0x023aU, 0x043aU,
    0x003bU, 0x3906U, 0x023bU, 0x043bU, 0x003cU, 0x3907U, 0x023cU, 0x043cU,
    0x0100U, 0x3908U, 0x023dU, 0x043dU, 0x0200U, 0x3909U, 0x023eU, 0x043eU,
    0x0300U, 0x390aU, 0x023fU, 0x043fU, 0x0400U, 0x390bU, 0x0240U, 0x0440U,
};

static const uint32_t kWordMask[5] = {0U, 0xFFU, 0xFFFFU, 0xFFFFFFU, 0xFFFFFFFFU};

static inline void copy_nonoverlap(uint8_t* dstp, const uint8_t* srcp, uint64_t n) {
    while (n >= 32) {
        memcpy(dstp, srcp, 16);
        memcpy(dstp + 16, srcp + 16, 16);
        dstp += 32;
        srcp += 32;
        n -= 32;
    }
    if (n >= 16) {
        memcpy(dstp, srcp, 16);
        dstp += 16;
        srcp += 16;
        n -= 16;
    }
    if (n) memcpy(dstp, srcp, (size_t)n);
}

HALO_NP_INTERNAL bool halo_np_snappy_decompress(const uint8_t* src, size_t src_len, uint8_t* dst, size_t dst_len) {
    const uint8_t* ip = src;
    const uint8_t* const iend = src + src_len;
    uint64_t expected = 0;
    if (!halo_np_read_varint64(&ip, iend, &expected) || expected != dst_len) return false;
    uint8_t* op = dst;
    uint8_t* const oend = dst + dst_len;
    const uint8_t* const iend_fast = ((size_t)(iend - ip) >= 20U) ? (iend - 20U) : ip;
    uint8_t* const oend_fast = (dst_len >= 64U) ? (oend - 64U) : dst;

    while (ip < iend_fast && op < oend_fast) {
        uint8_t tag = *ip++;
        uint16_t entry = kSnappyTable[tag];
        if ((tag & 3U) == 0U) {
            uint64_t len = (uint64_t)(entry & 0xFFU);
            if (HALO_NP_UNLIKELY(len == 0U)) {
                uint32_t nb = (uint32_t)(entry >> 8) & 7U;
                len = (uint64_t)(halo_np_load_u32le(ip) & kWordMask[nb]) + 1ULL;
                ip += nb;
                if (HALO_NP_UNLIKELY(len > (uint64_t)(iend - ip) || len > (uint64_t)(oend - op))) return false;
                memcpy(op, ip, (size_t)len);
                ip += (size_t)len;
                op += (size_t)len;
                continue;
            }
            if (HALO_NP_LIKELY(len <= 16U)) {
                memcpy(op, ip, 16);
                ip += (size_t)len;
                op += (size_t)len;
                continue;
            }
            if (HALO_NP_UNLIKELY(len > (uint64_t)(iend - ip))) return false;
            memcpy(op, ip, (size_t)len);
            ip += (size_t)len;
            op += (size_t)len;
            continue;
        }
        uint32_t nb = (uint32_t)(entry >> 8) & 7U;
        uint32_t len = (uint32_t)(entry & 0xFFU);
        uint32_t offset = ((uint32_t)(entry >> 11) << 8) | (halo_np_load_u32le(ip) & kWordMask[nb]);
        ip += nb;
        if (HALO_NP_UNLIKELY(offset == 0U || offset > (uint64_t)(op - dst))) return false;
        const uint8_t* csrc = op - offset;
        if (HALO_NP_LIKELY(offset >= 16U)) {
            memcpy(op, csrc, 16);
            if (len > 16U) {
                memcpy(op + 16, csrc + 16, 16);
                if (len > 32U) {
                    memcpy(op + 32, csrc + 32, 16);
                    if (len > 48U) memcpy(op + 48, csrc + 48, 16);
                }
            }
        } else if (offset >= 8U) {
            for (uint32_t j = 0; j < len; j += 8U) memcpy(op + j, csrc + j, 8);
        } else {
            for (uint32_t j = 0; j < len; ++j) op[j] = csrc[j];
        }
        op += len;
    }

    while (ip < iend) {
        uint8_t tag = *ip++;
        uint32_t kind = tag & 3U;
        if (kind == 0U) {
            uint32_t len_code = tag >> 2;
            uint64_t len = 0;
            if (len_code < 60U) {
                len = (uint64_t)len_code + 1ULL;
            } else {
                uint32_t nbytes = len_code - 59U;
                if ((size_t)(iend - ip) < nbytes) return false;
                uint32_t encoded = 0;
                for (uint32_t j = 0; j < nbytes; ++j) encoded |= (uint32_t)(*ip++) << (8U * j);
                len = (uint64_t)encoded + 1ULL;
            }
            if (len > (uint64_t)(iend - ip) || len > (uint64_t)(oend - op)) return false;
            memcpy(op, ip, (size_t)len);
            ip += (size_t)len;
            op += (size_t)len;
            continue;
        }
        uint64_t len = 0;
        uint64_t offset = 0;
        if (kind == 1U) {
            if (ip >= iend) return false;
            len = ((uint64_t)(tag >> 2) & 7U) + 4ULL;
            offset = ((uint64_t)(tag & 0xe0U) << 3) | *ip++;
        } else if (kind == 2U) {
            if ((size_t)(iend - ip) < 2U) return false;
            len = (uint64_t)(tag >> 2) + 1ULL;
            offset = (uint64_t)ip[0] | ((uint64_t)ip[1] << 8);
            ip += 2;
        } else {
            if ((size_t)(iend - ip) < 4U) return false;
            len = (uint64_t)(tag >> 2) + 1ULL;
            offset = halo_np_load_u32le(ip);
            ip += 4;
        }
        if (offset == 0U || offset > (uint64_t)(op - dst) || len > (uint64_t)(oend - op)) return false;
        const uint8_t* copy_src = op - offset;
        if (offset >= len) {
            copy_nonoverlap(op, copy_src, len);
        } else {
            for (uint64_t j = 0; j < len; ++j) op[j] = copy_src[j];
        }
        op += (size_t)len;
    }
    return op == oend;
}
