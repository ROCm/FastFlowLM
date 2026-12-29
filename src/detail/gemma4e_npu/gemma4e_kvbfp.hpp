// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file gemma4e_kvbfp.hpp
/// \brief Host-side helpers for the 8-bit block-float (kvbfp) global KV cache of Gemma4-E.
/// \note Each cached global KV head row (DH = 512) is quantized to int8 mantissas sharing one
///       unsigned biased exponent E (value = m * 2^(E - 133)), packed into 1040-byte records
///       ([km(512B) | Ek,Ev,0..0(8B) | vm(512B) | 0..0(8B)]) tiled in 8-token head-major blocks
///       (8320 bytes = 4160 bf16 elements per block: [130 chunks][8 tokens][8 bytes]).
///       Every quantized value has <= 7 mantissa bits and is bit-exact in bfloat16.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#if defined(__AVX2__)
#include <immintrin.h>
#endif
#include "buffer.hpp"
#include "typedef.hpp"
#include "utils/hybrid_state.hpp"

namespace gemma4e_kvbfp {

static constexpr uint32_t DH_GLOBAL    = 512;
static constexpr uint32_t RECORD_BYTES = 2 * DH_GLOBAL + 16;   // 1040 bytes
static constexpr uint32_t RECORD_BF16  = RECORD_BYTES / 2;     // 520 bf16s
static constexpr uint32_t BLOCK_TOKENS = 8;
static constexpr uint32_t BLOCK_BYTES  = BLOCK_TOKENS * RECORD_BYTES;  // 8320 bytes
static constexpr uint32_t BLOCK_BF16   = BLOCK_BYTES / 2;              // 4160 bf16s
static constexpr uint32_t CHUNKS_PER_RECORD = RECORD_BYTES / 8;        // 130 8-byte chunks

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

/// Quantize one bf16 row [0..hd-1] to int8 mantissas m[0..hd-1] + shared exponent E,
/// matching AIE2P kvb_quant_row bit-for-bit (round-to-nearest-even, saturating, E < 7 -> zero).
inline uint8_t quant_row_bf16(const bf16* src, size_t hd, int8_t* m) {
    const uint16_t* b = reinterpret_cast<const uint16_t*>(src);
    int E = 0;
#if defined(__AVX2__)
    __m256i vmax = _mm256_setzero_si256();
    const __m256i vmask = _mm256_set1_epi16(0x7FFF);
    for (size_t j = 0; j < hd; j += 16) {
        const __m256i v = _mm256_and_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + j)), vmask);
        vmax = _mm256_max_epu16(vmax, v);
    }
    alignas(32) uint16_t tmp[16];
    _mm256_store_si256(reinterpret_cast<__m256i*>(tmp), vmax);
    for (int i = 0; i < 16; ++i) {
        E = std::max(E, static_cast<int>(tmp[i] >> 7));
    }
#else
    for (size_t j = 0; j < hd; ++j) {
        E = std::max(E, static_cast<int>((b[j] & 0x7FFFu) >> 7));
    }
#endif
    if (E < 7) {
        std::memset(m, 0, hd);
        return static_cast<uint8_t>(E);
    }
    for (int pass = 0; pass < 2; ++pass, ++E) {
        const uint32_t fbits = static_cast<uint32_t>(260 - E) << 23;
        float scale = 0.0f;
        std::memcpy(&scale, &fbits, sizeof(float));
        int32_t top = 0;
#if defined(__AVX2__)
        const __m256 vscale = _mm256_set1_ps(scale);
        __m256i vtop = _mm256_setzero_si256();
        for (size_t j = 0; j < hd; j += 16) {
            const __m128i b0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + j));
            const __m128i b1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + j + 8));
            const __m256 f0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(b0), 16));
            const __m256 f1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(b1), 16));
            const __m256i q0 = _mm256_cvtps_epi32(_mm256_mul_ps(f0, vscale));
            const __m256i q1 = _mm256_cvtps_epi32(_mm256_mul_ps(f1, vscale));
            vtop = _mm256_max_epi32(vtop, _mm256_max_epi32(q0, q1));
            const __m256i p16 = _mm256_packs_epi32(q0, q1);
            const __m256i perm = _mm256_permute4x64_epi64(p16, 0xD8);
            const __m128i lo = _mm256_castsi256_si128(perm);
            const __m128i hi = _mm256_extracti128_si256(perm, 1);
            const __m128i p8 = _mm_packs_epi16(lo, hi);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(m + j), p8);
        }
        alignas(32) int32_t t32[8];
        _mm256_store_si256(reinterpret_cast<__m256i*>(t32), vtop);
        for (int i = 0; i < 8; ++i) top = std::max(top, t32[i]);
#else
        for (size_t j = 0; j < hd; ++j) {
            const uint32_t xbits = static_cast<uint32_t>(b[j]) << 16;
            float xf = 0.0f;
            std::memcpy(&xf, &xbits, sizeof(float));
            const int32_t q = static_cast<int32_t>(std::nearbyintf(xf * scale));
            top = std::max(top, q);
            m[j] = static_cast<int8_t>(std::max(-128, std::min(127, q)));
        }
#endif
        if (top <= 127) break;
    }
    return static_cast<uint8_t>(E);
}

/// Write one 1040B record into head h's 8-token block at position pos.
inline void scatter_record(uint8_t* head_base, size_t pos, const uint8_t* rec) {
    uint8_t* blk = head_base + (pos / BLOCK_TOKENS) * BLOCK_BYTES;
    const size_t slot = pos % BLOCK_TOKENS;
    for (size_t c = 0; c < CHUNKS_PER_RECORD; ++c) {
        std::memcpy(blk + c * 64 + slot * 8, rec + c * 8, 8);
    }
}

/// Read one 1040B record out of head h's 8-token block at position pos.
inline void gather_record(const uint8_t* head_base, size_t pos, uint8_t* rec) {
    const uint8_t* blk = head_base + (pos / BLOCK_TOKENS) * BLOCK_BYTES;
    const size_t slot = pos % BLOCK_TOKENS;
    for (size_t c = 0; c < CHUNKS_PER_RECORD; ++c) {
        std::memcpy(rec + c * 8, blk + c * 64 + slot * 8, 8);
    }
}

/// Zero a single token slot inside head h's 8-token block at position pos.
inline void zero_slot(uint8_t* head_base, size_t pos) {
    uint8_t* blk = head_base + (pos / BLOCK_TOKENS) * BLOCK_BYTES;
    const size_t slot = pos % BLOCK_TOKENS;
    for (size_t c = 0; c < CHUNKS_PER_RECORD; ++c) {
        std::memset(blk + c * 64 + slot * 8, 0, 8);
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

/// Unpack one token position's K and V rows from the head-major kvbfp cache into bf16 (exact).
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

template <typename Buf>
inline void sync_buf_from_device(Buf& buf, size_t offset_bytes, size_t size_bytes) {
    if constexpr (requires(Buf& b) { b.sync_range_from_device_exact(offset_bytes, size_bytes); }) {
        buf.sync_range_from_device_exact(offset_bytes, size_bytes);
    } else if constexpr (requires(Buf& b) { b.sync_range_from_device(offset_bytes, size_bytes); }) {
        buf.sync_range_from_device(offset_bytes, size_bytes);
    } else {
        buf.sync_from_device();
    }
}

template <typename Buf>
inline void sync_buf_to_device(Buf& buf, size_t offset_bytes, size_t size_bytes) {
    if constexpr (requires(Buf& b) { b.sync_range_to_device_exact(offset_bytes, size_bytes); }) {
        buf.sync_range_to_device_exact(offset_bytes, size_bytes);
    } else if constexpr (requires(Buf& b) { b.sync_range_to_device(offset_bytes, size_bytes); }) {
        buf.sync_range_to_device(offset_bytes, size_bytes);
    } else {
        buf.sync_to_device();
    }
}

/// Sync and unpack existing global kvbfp positions [0, L_begin) from decoding_cache into
/// prefill_k / prefill_v (BF16 row-major).
inline void unpack_prefill_global_prefix(
    buffer<bf16>& decoding_cache,
    bf16* prefill_k,
    bf16* prefill_v,
    uint32_t max_l,
    uint32_t L_begin,
    uint32_t DK,
    uint32_t DV
) {
    if (L_begin == 0) return;
    const uint32_t dh = DH_GLOBAL;
    const uint32_t num_kv_heads = static_cast<uint32_t>(DK) / dh;
    const size_t hbytes = head_stride_bytes(max_l);
    const size_t sync_blks = (static_cast<size_t>(L_begin) + BLOCK_TOKENS - 1) / BLOCK_TOKENS;
    for (uint32_t h = 0; h < num_kv_heads; ++h) {
        sync_buf_from_device(decoding_cache, h * hbytes, sync_blks * BLOCK_BYTES);
    }
    #pragma omp parallel for schedule(static) if(L_begin >= 64)
    for (int64_t p = 0; p < static_cast<int64_t>(L_begin); ++p) {
        unpack_token(
            decoding_cache.data(), max_l, num_kv_heads, dh, static_cast<size_t>(p),
            prefill_k + static_cast<size_t>(p) * DK,
            prefill_v + static_cast<size_t>(p) * DV
        );
    }
}

/// Pack rows [0, L_effective) from k_new / v_new into positions [L_begin, L_begin + L_effective)
/// of decoding_cache, zeroing any unused trailing slots in the final touched block, and sync
/// touched device byte ranges per KV head.
inline void pack_and_sync_global_cache(
    const bf16* k_new,
    const bf16* v_new,
    buffer<bf16>& decoding_cache,
    uint32_t max_l,
    uint32_t L_begin,
    uint32_t L_effective,
    uint32_t DK,
    uint32_t DV
) {
    if (L_effective == 0) return;
    const uint32_t dh = DH_GLOBAL;
    const uint32_t num_kv_heads = static_cast<uint32_t>(DK) / dh;
    const size_t hbytes = head_stride_bytes(max_l);
    const uint32_t L_end = L_begin + L_effective;

    const uint32_t blk_first = L_begin / BLOCK_TOKENS;
    const uint32_t blk_end   = (L_end + BLOCK_TOKENS - 1) / BLOCK_TOKENS;
    const uint32_t n_blks    = blk_end - blk_first;

    // Preserve device-written slots [blk_first*8 .. L_begin-1] when appending mid-block
    // (e.g. multi-turn / prefix-continued prefill on layers that skip unpack_prefill_global_prefix).
    if ((L_begin % BLOCK_TOKENS) != 0) {
        for (uint32_t h = 0; h < num_kv_heads; ++h) {
            sync_buf_from_device(
                decoding_cache,
                h * hbytes + static_cast<size_t>(blk_first) * BLOCK_BYTES,
                BLOCK_BYTES
            );
        }
    }

    #pragma omp parallel for schedule(static) if(n_blks >= 8)
    for (int64_t bi = 0; bi < static_cast<int64_t>(n_blks); ++bi) {
        const uint32_t b = blk_first + static_cast<uint32_t>(bi);
        for (uint32_t s = 0; s < BLOCK_TOKENS; ++s) {
            const uint32_t pos = b * BLOCK_TOKENS + s;
            if (pos >= L_begin && pos < L_end) {
                const size_t rel = static_cast<size_t>(pos - L_begin);
                pack_token(
                    decoding_cache.data(), max_l, num_kv_heads, dh, pos,
                    k_new + rel * DK, v_new + rel * DV
                );
            } else if (pos >= L_end) {
                uint8_t* base = reinterpret_cast<uint8_t*>(decoding_cache.data());
                for (uint32_t h = 0; h < num_kv_heads; ++h) {
                    zero_slot(base + h * hbytes, pos);
                }
            }
        }
    }

    for (uint32_t h = 0; h < num_kv_heads; ++h) {
        sync_buf_to_device(
            decoding_cache,
            h * hbytes + static_cast<size_t>(blk_first) * BLOCK_BYTES,
            static_cast<size_t>(n_blks) * BLOCK_BYTES
        );
    }
}

/// Pack rows [0, L_effective) from k_new / v_new into positions [L_begin, L_begin + L_effective)
/// of decoding_cache, zeroing any unused trailing slots in the final touched block, and sync touched
/// device byte ranges per KV head. If L_begin > 0, first unpacks existing positions [0, L_begin)
/// into prefill_k / prefill_v.
inline void sync_prefill_global_cache(
    const bf16* k_new,
    const bf16* v_new,
    bf16* prefill_k,
    bf16* prefill_v,
    buffer<bf16>& decoding_cache,
    uint32_t max_l,
    uint32_t L_begin,
    uint32_t L_effective,
    uint32_t DK,
    uint32_t DV
) {
    unpack_prefill_global_prefix(decoding_cache, prefill_k, prefill_v, max_l, L_begin, DK, DV);
    std::memcpy(prefill_k + static_cast<size_t>(L_begin) * DK, k_new, static_cast<size_t>(L_effective) * DK * sizeof(bf16));
    std::memcpy(prefill_v + static_cast<size_t>(L_begin) * DV, v_new, static_cast<size_t>(L_effective) * DV * sizeof(bf16));
    pack_and_sync_global_cache(k_new, v_new, decoding_cache, max_l, L_begin, L_effective, DK, DV);
}

/// Zero positions [from_pos, to_pos) of a global kvbfp cache buffer on host + device.
inline void zero_range(buffer<bf16>& cache, uint32_t max_l, uint32_t num_kv_heads, size_t from_pos, size_t to_pos) {
    const size_t cap_pos = static_cast<size_t>(max_blocks(max_l)) * BLOCK_TOKENS;
    to_pos = std::min(to_pos, cap_pos);
    if (to_pos <= from_pos) return;

    cache.sync_from_device();
    uint8_t* base = reinterpret_cast<uint8_t*>(cache.data());
    const size_t hbytes = head_stride_bytes(max_l);
    const size_t full_blk_begin = (from_pos + BLOCK_TOKENS - 1) / BLOCK_TOKENS;
    const size_t full_blk_end   = to_pos / BLOCK_TOKENS;

    for (uint32_t h = 0; h < num_kv_heads; ++h) {
        uint8_t* hbase = base + h * hbytes;
        const size_t head_end = std::min(to_pos, full_blk_begin * BLOCK_TOKENS);
        for (size_t p = from_pos; p < head_end; ++p) {
            zero_slot(hbase, p);
        }
        if (full_blk_end > full_blk_begin) {
            std::memset(
                hbase + full_blk_begin * BLOCK_BYTES,
                0,
                (full_blk_end - full_blk_begin) * BLOCK_BYTES
            );
        }
        const size_t tail_start = std::max(from_pos, full_blk_end * BLOCK_TOKENS);
        for (size_t p = tail_start; p < to_pos; ++p) {
            zero_slot(hbase, p);
        }
    }
    cache.sync_to_device();
}

// ---- saved-state helpers (hybrid_engine_state) ----
// Each saved global position stores num_kv_heads * RECORD_BF16 bf16 elements in st.kv_k[i] (st.kv_v[i] empty).

inline std::unique_ptr<hybrid_engine_state> state_new(size_t global_layers, uint32_t num_kv_heads, size_t fixed_bytes) {
    const size_t row_bytes = global_layers * static_cast<size_t>(num_kv_heads) * RECORD_BYTES;
    return std::make_unique<hybrid_engine_state>(fixed_bytes, row_bytes);
}

template <class Caches>
int state_read(
    hybrid_engine_state& st,
    Caches& kv_caches,
    uint32_t max_l,
    uint32_t num_kv_heads,
    int length,
    int kv_from,
    const std::vector<bool>& attn_mask
) {
    kv_from = std::clamp(kv_from, 0, length);
    const size_t rows = static_cast<size_t>(length - kv_from);
    const size_t layers = kv_caches.size();
    const size_t rec_elems = static_cast<size_t>(num_kv_heads) * RECORD_BF16;
    const size_t hbytes = head_stride_bytes(max_l);

    st.state.assign(layers, buffer<bf16>());
    st.kv_k.resize(layers);
    st.kv_v.assign(layers, buffer<bf16>());

    for (size_t i = 0; i < layers; ++i) {
        if (rows == 0 || !attn_mask[i]) {
            st.kv_k[i] = buffer<bf16>();
            continue;
        }
        kv_caches[i].sync_from_device();
        if (st.kv_k[i].size() != rows * rec_elems) {
            st.kv_k[i] = buffer<bf16>(rows * rec_elems);
        }
        const uint8_t* src_base = reinterpret_cast<const uint8_t*>(kv_caches[i].data());
        uint8_t* dst_base = reinterpret_cast<uint8_t*>(st.kv_k[i].data());
        for (size_t r = 0; r < rows; ++r) {
            const size_t pos = static_cast<size_t>(kv_from) + r;
            for (uint32_t h = 0; h < num_kv_heads; ++h) {
                gather_record(src_base + h * hbytes, pos, dst_base + (r * num_kv_heads + h) * RECORD_BYTES);
            }
        }
    }
    st.filled = true;
    st.context_length = length;
    st.kv_from = kv_from;
    st.general_token_idx = length;
    return length;
}

template <class Caches>
int state_write_kv(
    const hybrid_engine_state& st,
    Caches& kv_caches,
    uint32_t max_l,
    uint32_t num_kv_heads,
    const std::vector<bool>& attn_mask
) {
    const size_t layers = kv_caches.size();
    const size_t rec_elems = static_cast<size_t>(num_kv_heads) * RECORD_BF16;
    if (!st.filled || st.state.size() != layers || st.kv_k.size() != layers || st.kv_v.size() != layers ||
        st.context_length < st.kv_from || static_cast<size_t>(st.context_length) > max_l) {
        return -1;
    }
    const size_t rows = static_cast<size_t>(st.context_length - st.kv_from);
    for (size_t i = 0; i < layers; ++i) {
        if (rows > 0 && attn_mask[i] && (st.kv_k[i].size() != rows * rec_elems || st.kv_v[i].size() != 0)) {
            return -1;
        }
    }
    if (rows == 0) return st.context_length;

    const size_t hbytes = head_stride_bytes(max_l);
    for (size_t i = 0; i < layers; ++i) {
        if (!attn_mask[i]) continue;
        kv_caches[i].sync_from_device();
        uint8_t* dst_base = reinterpret_cast<uint8_t*>(kv_caches[i].data());
        const uint8_t* src_base = reinterpret_cast<const uint8_t*>(const_cast<bf16*>(st.kv_k[i].data()));
        for (size_t r = 0; r < rows; ++r) {
            const size_t pos = static_cast<size_t>(st.kv_from) + r;
            for (uint32_t h = 0; h < num_kv_heads; ++h) {
                scatter_record(dst_base + h * hbytes, pos, src_base + (r * num_kv_heads + h) * RECORD_BYTES);
            }
        }
        kv_caches[i].sync_to_device();
    }
    return st.context_length;
}

}  // namespace gemma4e_kvbfp
