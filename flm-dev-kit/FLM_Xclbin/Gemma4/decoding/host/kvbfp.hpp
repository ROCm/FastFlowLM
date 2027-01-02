// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file kvbfp.hpp
/// \brief Standalone host testbench helpers for the 8-bit block-float (kvbfp) global KV cache.
/// \note Each cached global KV head row (DH = 512) is quantized to int8 mantissas sharing one
///       unsigned biased exponent E (value = m * 2^(E - 133)), packed into 1040-byte records
///       ([km(512B) | Ek,Ev,0..0(8B) | vm(512B) | 0..0(8B)]) tiled in 8-token head-major blocks
///       (8320 bytes = 4160 bf16 elements per block: [130 chunks][8 tokens][8 bytes]).
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include "typedef.hpp"

namespace gemma4_kvbfp {

static constexpr uint32_t DH_GLOBAL         = 512;
static constexpr uint32_t RECORD_BYTES      = 2 * DH_GLOBAL + 16;          // 1040 bytes
static constexpr uint32_t RECORD_BF16       = RECORD_BYTES / 2;            // 520 bf16s
static constexpr uint32_t BLOCK_TOKENS      = 8;
static constexpr uint32_t BLOCK_BYTES       = BLOCK_TOKENS * RECORD_BYTES; // 8320 bytes
static constexpr uint32_t BLOCK_BF16        = BLOCK_BYTES / 2;             // 4160 bf16s
static constexpr uint32_t CHUNKS_PER_RECORD = RECORD_BYTES / 8;            // 130 8-byte chunks

inline constexpr uint32_t max_blocks(uint32_t max_l) {
    return (max_l + BLOCK_TOKENS - 1) / BLOCK_TOKENS;
}

inline constexpr size_t head_stride_bf16(uint32_t max_l) {
    return static_cast<size_t>(max_blocks(max_l)) * BLOCK_BF16;
}

inline constexpr size_t head_stride_bytes(uint32_t max_l) {
    return head_stride_bf16(max_l) * sizeof(bf16);
}

inline constexpr size_t cache_bf16_elems(uint32_t max_l, uint32_t num_kv_heads) {
    return head_stride_bf16(max_l) * num_kv_heads;
}

struct slice_desc_t {
    uint32_t ctl = 0;          // (tail_valid << 24) | num_blocks
    uint32_t offset_bf16 = 0;  // start offset in kv_cache buffer (bf16 units)
    uint32_t len_bf16 = 0;     // transfer length in bf16 units
};

inline std::array<slice_desc_t, 4> slice_plan(uint32_t L, uint32_t num_kv_heads, uint32_t max_l) {
    std::array<slice_desc_t, 4> out{};
    if (L == 0) return out;
    const uint32_t nblk = (L + BLOCK_TOKENS - 1) / BLOCK_TOKENS;
    const uint32_t tail_valid = ((L - 1) % BLOCK_TOKENS) + 1;

    if (num_kv_heads == 1) {
        const uint32_t base = nblk / 4;
        const uint32_t rem  = nblk % 4;
        uint32_t cur = 0;
        for (uint32_t s = 0; s < 4; ++s) {
            const uint32_t cnt = base + (s < rem ? 1u : 0u);
            if (cnt > 0) {
                const uint32_t last_blk = cur + cnt - 1;
                const uint32_t stail = (last_blk == nblk - 1) ? tail_valid : BLOCK_TOKENS;
                out[s].ctl = (stail << 24) | cnt;
                out[s].offset_bf16 = cur * BLOCK_BF16;
                out[s].len_bf16 = cnt * BLOCK_BF16;
            }
            cur += cnt;
        }
    } else {
        const uint32_t base = nblk / 2;
        const uint32_t rem  = nblk % 2;
        const uint32_t hstride = static_cast<uint32_t>(head_stride_bf16(max_l));
        for (uint32_t h = 0; h < 2; ++h) {
            uint32_t cur = 0;
            for (uint32_t k = 0; k < 2; ++k) {
                const uint32_t s = 2 * h + k;
                const uint32_t cnt = base + (k < rem ? 1u : 0u);
                if (cnt > 0) {
                    const uint32_t last_blk = cur + cnt - 1;
                    const uint32_t stail = (last_blk == nblk - 1) ? tail_valid : BLOCK_TOKENS;
                    out[s].ctl = (stail << 24) | cnt;
                    out[s].offset_bf16 = h * hstride + cur * BLOCK_BF16;
                    out[s].len_bf16 = cnt * BLOCK_BF16;
                }
                cur += cnt;
            }
        }
    }
    return out;
}

/// Quantize one bf16 row [0..hd-1] to int8 mantissas + shared exponent E,
/// matching AIE2P kvb_quant_row bit-for-bit (round-to-nearest-even, saturating, E < 7 -> zero).
inline uint8_t quant_row_bf16(const bf16* src, size_t hd, int8_t* m) {
    const uint16_t* b = reinterpret_cast<const uint16_t*>(src);
    int E = 0;
    for (size_t j = 0; j < hd; ++j) {
        E = std::max(E, static_cast<int>((b[j] & 0x7FFFu) >> 7));
    }
    if (E < 7) {
        std::memset(m, 0, hd);
        return static_cast<uint8_t>(E);
    }
    for (int pass = 0; pass < 2; ++pass, ++E) {
        const uint32_t fbits = static_cast<uint32_t>(260 - E) << 23;
        float scale = 0.0f;
        std::memcpy(&scale, &fbits, sizeof(float));
        int32_t top = 0;
        for (size_t j = 0; j < hd; ++j) {
            const uint32_t xbits = static_cast<uint32_t>(b[j]) << 16;
            float xf = 0.0f;
            std::memcpy(&xf, &xbits, sizeof(float));
            const int32_t q = static_cast<int32_t>(std::nearbyintf(xf * scale));
            top = std::max(top, q);
            m[j] = static_cast<int8_t>(std::max(-128, std::min(127, q)));
        }
        if (top <= 127) break;
    }
    return static_cast<uint8_t>(E);
}

inline void scatter_record(uint8_t* head_base, size_t pos, const uint8_t* rec) {
    uint8_t* blk = head_base + (pos / BLOCK_TOKENS) * BLOCK_BYTES;
    const size_t slot = pos % BLOCK_TOKENS;
    for (size_t c = 0; c < CHUNKS_PER_RECORD; ++c) {
        std::memcpy(blk + c * 64 + slot * 8, rec + c * 8, 8);
    }
}

/// Pack one token position's K and V rows (num_kv_heads * dh bf16s each) into the head-major kvbfp cache.
inline void pack_token(
    bf16* cache,
    uint32_t max_l,
    uint32_t num_kv_heads,
    uint32_t dh,
    size_t pos,
    const bf16* k_row,
    const bf16* v_row
) {
    uint8_t* base = reinterpret_cast<uint8_t*>(cache);
    const size_t hbytes = head_stride_bytes(max_l);
    alignas(64) uint8_t rec[RECORD_BYTES];
    for (uint32_t h = 0; h < num_kv_heads; ++h) {
        const uint8_t ek = quant_row_bf16(k_row + h * dh, dh, reinterpret_cast<int8_t*>(rec));
        const uint8_t ev = quant_row_bf16(v_row + h * dh, dh, reinterpret_cast<int8_t*>(rec + dh + 8));
        std::memset(rec + dh, 0, 8);
        rec[dh] = ek;
        rec[dh + 1] = ev;
        std::memset(rec + 2 * dh + 8, 0, 8);
        scatter_record(base + h * hbytes, pos, rec);
    }
}

/// Unpack one token position's K and V rows from the head-major kvbfp cache into bf16.
/// Either k_out or v_out may be nullptr when only one half is requested.
inline void unpack_token(
    const bf16* cache,
    uint32_t max_l,
    uint32_t num_kv_heads,
    uint32_t dh,
    size_t pos,
    bf16* k_out,
    bf16* v_out
) {
    const uint8_t* base = reinterpret_cast<const uint8_t*>(cache);
    const size_t hbytes = head_stride_bytes(max_l);
    for (uint32_t h = 0; h < num_kv_heads; ++h) {
        const uint8_t* blk = base + h * hbytes + (pos / BLOCK_TOKENS) * BLOCK_BYTES;
        const size_t slot = pos % BLOCK_TOKENS;
        const uint8_t* e = blk + (dh / 8) * 64 + slot * 8;
        if (k_out) {
            const float sk = std::ldexp(1.0f, static_cast<int>(e[0]) - 133);
            bf16* dst = k_out + h * dh;
            for (size_t c = 0; c < dh / 8; ++c) {
                const int8_t* km = reinterpret_cast<const int8_t*>(blk + c * 64 + slot * 8);
                for (size_t i = 0; i < 8; ++i) {
                    dst[c * 8 + i] = static_cast<bf16>(static_cast<float>(km[i]) * sk);
                }
            }
        }
        if (v_out) {
            const float sv = std::ldexp(1.0f, static_cast<int>(e[1]) - 133);
            bf16* dst = v_out + h * dh;
            const uint8_t* vblk = blk + BLOCK_BYTES / 2;
            for (size_t c = 0; c < dh / 8; ++c) {
                const int8_t* vm = reinterpret_cast<const int8_t*>(vblk + c * 64 + slot * 8);
                for (size_t i = 0; i < 8; ++i) {
                    dst[c * 8 + i] = static_cast<bf16>(static_cast<float>(vm[i]) * sv);
                }
            }
        }
    }
}

}  // namespace gemma4_kvbfp
