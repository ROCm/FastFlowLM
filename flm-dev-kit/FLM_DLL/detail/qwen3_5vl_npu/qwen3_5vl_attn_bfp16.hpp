// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file qwen3_5vl_attn_bfp16.hpp
/// \brief The host side of the prefill's bfp16 attention (app attnc of the prefill switches,
///        FLM_Xclbin/Qwen3_5/gated_attention_prefill_chunked): q, K and V^T go to the array as bfp16
///        tiles (288 B per row of 256 dh) instead of bf16 rows. The packers are copies of
///        FLM_DLL/detail/hunyuan_npu/hunyuan_bfp16.hpp's (AGENTS.md: no inline headers shared across
///        detail/ dirs), the per-layer K / V^T copy follows MiniCPM-V's update_kv_bfp16.
#pragma once
#include <immintrin.h>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>
#include <omp.h>
#include "buffer.hpp"
#include "typedef.hpp"

namespace qwen3_5vl_bfp16 {

// 16 rows (row_stride apart) x Din -> bfp16 tiles [Din / 8][2 row blocks][72 B]: 8 dh of one row share an exponent
// (the AIE2P bf16 -> bfp16 truncation)
inline void tile_group(uint8_t* group_tiles, const bf16* rows, int Din, int row_stride){
    const size_t stride = row_stride;
    const __m512i xor1 = _mm512_set_epi32(14, 15, 12, 13, 10, 11, 8, 9, 6, 7, 4, 5, 2, 3, 0, 1);
    const __m512i xor2 = _mm512_set_epi32(13, 12, 15, 14, 9, 8, 11, 10, 5, 4, 7, 6, 1, 0, 3, 2);
    const __m512i xor4 = _mm512_set_epi32(11, 10, 9, 8, 15, 14, 13, 12, 3, 2, 1, 0, 7, 6, 5, 4);
    const __m512i exp_mask = _mm512_set1_epi32(0xFF);
    const __m512i mantissa_mask = _mm512_set1_epi32(0x7FFFFF);
    const __m512i implicit_one = _mm512_set1_epi32(0x800000);
    const __m512i zero = _mm512_setzero_si512();

    for (int kb = 0; kb < Din / 8; kb += 2) {
        uint8_t* tile_pair = group_tiles + (size_t)kb * 144;
        for (int r = 0; r < 16; r++) {
            __m512i bits = _mm512_castps_si512(bf16o_fp32_512(_mm256_loadu_si256((const __m256i*)(rows + r * stride + kb * 8))));
            __m512i exp = _mm512_and_si512(_mm512_srli_epi32(bits, 23), exp_mask);
            __m512i max_exp = _mm512_max_epu32(exp, _mm512_permutexvar_epi32(xor1, exp));
            max_exp = _mm512_max_epu32(max_exp, _mm512_permutexvar_epi32(xor2, max_exp));
            max_exp = _mm512_max_epu32(max_exp, _mm512_permutexvar_epi32(xor4, max_exp));

            __m512i magnitude = _mm512_and_si512(bits, mantissa_mask);
            __mmask16 normal = _mm512_cmpneq_epi32_mask(exp, zero);
            magnitude = _mm512_mask_or_epi32(magnitude, normal, magnitude, implicit_one);
            __mmask16 negative = _mm512_cmplt_epi32_mask(bits, zero);
            __m512i mantissa = _mm512_mask_sub_epi32(magnitude, negative, zero, magnitude);
            __m512i shift = _mm512_min_epi32(_mm512_add_epi32(_mm512_sub_epi32(max_exp, exp), _mm512_set1_epi32(17)), _mm512_set1_epi32(31));
            __m128i q8 = _mm512_cvtepi32_epi8(_mm512_srav_epi32(mantissa, shift));

            uint8_t* block_0 = tile_pair + (r / 8) * 72 + (r % 8) * 9;
            uint8_t* block_1 = block_0 + 144;
            block_0[0] = (uint8_t)_mm_cvtsi128_si32(_mm512_castsi512_si128(max_exp));
            block_1[0] = (uint8_t)_mm_cvtsi128_si32(_mm512_extracti32x4_epi32(max_exp, 2));
            _mm_storel_epi64((__m128i*)(block_0 + 1), q8);
            _mm_storel_epi64((__m128i*)(block_1 + 1), _mm_srli_si128(q8, 8));
        }
    }
}

// 16 keys (row_stride apart) x Din of V -> V^T bfp16 tiles [Din / 8][2 key blocks][72 B]: a tile is 8 dh x 8 keys,
// each dh one block of its 8 keys (same rounding as tile_group)
inline void vt_tile_group(uint8_t* group_tiles, const bf16* rows, int Din, int row_stride){
    const __m256i exp_mask = _mm256_set1_epi32(0xFF);
    const __m256i mantissa_mask = _mm256_set1_epi32(0x7FFFFF);
    const __m256i implicit_one = _mm256_set1_epi32(0x800000);
    const __m256i zero = _mm256_setzero_si256();

    for (int kg = 0; kg < 2; kg++) {
        for (int j = 0; j < Din / 8; j++) {
            __m256i bits[8];
            __m256i max_exp = zero;
            for (int k = 0; k < 8; k++) {
                const __m128i v = _mm_loadu_si128((const __m128i*)(rows + (size_t)(kg * 8 + k) * row_stride + j * 8));
                bits[k] = _mm256_slli_epi32(_mm256_cvtepu16_epi32(v), 16);
                max_exp = _mm256_max_epu32(max_exp, _mm256_and_si256(_mm256_srli_epi32(bits[k], 23), exp_mask));
            }
            alignas(32) uint32_t exps[8];
            _mm256_store_si256((__m256i*)exps, max_exp);
            uint8_t* tile = group_tiles + ((size_t)j * 2 + kg) * 72;
            for (int r = 0; r < 8; r++) {
                tile[r * 9] = (uint8_t)exps[r];
            }
            for (int k = 0; k < 8; k++) {
                __m256i exp = _mm256_and_si256(_mm256_srli_epi32(bits[k], 23), exp_mask);
                __m256i magnitude = _mm256_and_si256(bits[k], mantissa_mask);
                magnitude = _mm256_mask_or_epi32(magnitude, _mm256_cmpneq_epi32_mask(exp, zero), magnitude, implicit_one);
                __m256i mantissa = _mm256_mask_sub_epi32(magnitude, _mm256_cmplt_epi32_mask(bits[k], zero), zero, magnitude);
                __m256i shift = _mm256_min_epi32(_mm256_add_epi32(_mm256_sub_epi32(max_exp, exp), _mm256_set1_epi32(17)), _mm256_set1_epi32(31));
                alignas(16) uint8_t q8[16];
                _mm_store_si128((__m128i*)q8, _mm256_cvtepi32_epi8(_mm256_srav_epi32(mantissa, shift)));
                for (int r = 0; r < 8; r++) {
                    tile[r * 9 + 1 + k] = q8[r];
                }
            }
        }
    }
}

/// q and the attention layers' K / V^T as the attnc kernel reads them. Each layer keeps its bfp16 copy across
/// prefills: rows [0, valid) are already converted from that layer's bf16 cache.
struct attn_tiles {
    struct layer_t {
        buffer<u8> tiles;   // K [kv head][rows][288 B], then V^T [kv head][rows] chunk-major per 128 keys
        int rows = 0;
        int valid = 0;
    };
    int DH = 0, DQ = 0, DK = 0, heads = 0, kv_heads = 0;
    buffer<u8> qb;
    int qb_rows = 0;
    std::vector<layer_t> layers;
    int kv_rows = 0;   // rows per kv head of every layer's buffer

    size_t row_bytes() const { return (size_t)DH * 9 / 8; }

    /// the host changed the bf16 KV caches from row from_row on (restore, clear, write_state): convert those again
    void cache_changed(int from_row) {
        for (auto& l : layers) l.valid = std::min(l.valid, from_row);
    }

    /// q rows [row0, L) (rotated, row stride DQ; row0 a multiple of 16) -> tiles [head][L_padded / 16]
    template <typename App>
    void convert_q(App& app, const bf16* q, int L, int L_padded, int threads, int row0 = 0) {
        const size_t rb = row_bytes();
        if (qb_rows != L_padded) {
            qb = app.template create_bo_buffer<u8>((size_t)L_padded * heads * rb);
            memset(qb.data(), 0, qb.size());   // rows past L: finite tiles
            qb.sync_to_device();
            qb_rows = L_padded;
        }
        const int real_groups = (L + 15) / 16, g0 = row0 / 16, groups = real_groups - g0;
        #pragma omp parallel for num_threads(threads) schedule(static)
        for (int i = 0; i < heads * groups; i++) {
            const int h = i / groups;
            const int group = g0 + i % groups;
            uint8_t* out = qb.data() + ((size_t)h * L_padded + group * 16) * rb;
            if (group * 16 + 16 <= L) {
                tile_group(out, q + (size_t)group * 16 * DQ + h * DH, DH, DQ);
            } else {
                // the last group is partly padding: its rows past L come from a zeroed scratch
                alignas(64) bf16 tmp[16 * 256];
                const int n = L - group * 16;
                memset(tmp, 0, sizeof(tmp));
                for (int r = 0; r < n; r++) memcpy(tmp + r * DH, q + (size_t)(group * 16 + r) * DQ + h * DH, DH * sizeof(bf16));
                tile_group(out, tmp, DH, DH);
            }
        }
        for (int h = 0; h < heads; h++)
            qb.sync_range_to_device_exact(((size_t)h * L_padded + g0 * 16) * rb, (size_t)groups * 16 * rb);
    }

    /// bring layer li's copy up to date with its bf16 cache (K rows [row][DK] at 0, V at the middle) up to the last
    /// 128-key block the kernel reads. Rows past L_begin + L are zero tiles: masked, but the 8 keys of a V^T block
    /// share an exponent, so garbage there would cost its valid neighbours precision.
    template <typename App>
    void update_kv(App& app, int li, buffer<bf16>& cache, int L_begin, int L, int L_padded, int threads) {
        const size_t rb = row_bytes();
        const int needed = (L_begin + L_padded + 127) / 128 * 128;
        const int cache_rows = (int)(cache.size() / 2 / DK);
        if (needed > kv_rows) {
            // grow by 1.5x in 4096-row steps, but not past the bf16 cache (rounded up to a 128-row key block)
            const int grown = (std::max(needed, kv_rows * 3 / 2) + 4095) / 4096 * 4096;
            kv_rows = std::max(needed, std::min(grown, (cache_rows + 127) / 128 * 128));
        }
        if ((int)layers.size() <= li) layers.resize(li + 1);
        layer_t& l = layers[li];
        if (l.rows != kv_rows) {
            // grown (or first use): the converted rows move to the new buffer, whole 128-key blocks (chunk-major V^T)
            buffer<u8> bigger = app.template create_bo_buffer<u8>((size_t)2 * kv_heads * kv_rows * rb);
            int keep = l.rows > 0 ? std::min(l.valid, l.rows) : 0;
            keep = std::min((keep + 127) / 128 * 128, l.rows);
            for (int part = 0; part < 2 * kv_heads && keep > 0; part++) {
                memcpy(bigger.data() + (size_t)part * kv_rows * rb, l.tiles.data() + (size_t)part * l.rows * rb, (size_t)keep * rb);
                bigger.sync_range_to_device_exact((size_t)part * kv_rows * rb, (size_t)keep * rb);
            }
            l.tiles = std::move(bigger);
            l.rows = kv_rows;
            l.valid = l.valid > 0 ? std::min(l.valid, keep) : 0;
        }

        const int group_begin = std::min(l.valid, L_begin) / 16;
        const int group_end = needed / 16;
        const int groups = group_end - group_begin;
        const int end_row = L_begin + L;
        // rows [group_begin * 16, L_begin) were written by the array (decode, verify): read them back first
        if (L_begin > group_begin * 16) {
            const size_t back = (size_t)(L_begin - group_begin * 16) * DK * sizeof(bf16);
            cache.sync_range_from_device_exact((size_t)group_begin * 16 * DK * sizeof(bf16), back);
            cache.sync_range_from_device_exact((cache.size() / 2 + (size_t)group_begin * 16 * DK) * sizeof(bf16), back);
        }
        const bf16* k_cache = cache.data();
        const bf16* v_cache = cache.data() + cache.size() / 2;
        #pragma omp parallel for num_threads(threads) schedule(static)
        for (int i = 0; i < kv_heads * groups; i++) {
            const int h = i / groups;
            const int g = group_begin + i % groups;
            uint8_t* k_out = l.tiles.data() + ((size_t)h * l.rows + g * 16) * rb;
            // V^T of this key group through a scratch, scattered into the chunk-major layout: 128-key block g / 8,
            // key group kt = g % 8, chunk c, dh block pair dp -> 288 B at c * 4608 + dp * 2304 + kt * 288 of the
            // block, from the group's dh blocks 4c + 2dp, 4c + 2dp + 1
            alignas(64) uint8_t vt_group[4608];
            if (g * 16 >= end_row || g * 16 + 16 > cache_rows) {
                memset(k_out, 0, 16 * rb);
                memset(vt_group, 0, 16 * rb);
            } else if (g * 16 + 16 <= end_row) {
                tile_group(k_out, k_cache + (size_t)g * 16 * DK + h * DH, DH, DK);
                vt_tile_group(vt_group, v_cache + (size_t)g * 16 * DK + h * DH, DH, DK);
            } else {
                alignas(64) bf16 tmp[16 * 256];
                const int n = end_row - g * 16;
                memset(tmp, 0, sizeof(tmp));
                for (int r = 0; r < n; r++) memcpy(tmp + r * DH, k_cache + (size_t)(g * 16 + r) * DK + h * DH, DH * sizeof(bf16));
                tile_group(k_out, tmp, DH, DH);
                memset(tmp, 0, sizeof(tmp));
                for (int r = 0; r < n; r++) memcpy(tmp + r * DH, v_cache + (size_t)(g * 16 + r) * DK + h * DH, DH * sizeof(bf16));
                vt_tile_group(vt_group, tmp, DH, DH);
            }
            uint8_t* block = l.tiles.data() + ((size_t)(kv_heads + h) * l.rows + (size_t)(g / 8) * 128) * rb;
            for (int c = 0; c < 8; c++)
                for (int dp = 0; dp < 2; dp++)
                    memcpy(block + (size_t)c * 4608 + (size_t)dp * 2304 + (size_t)(g % 8) * 288, vt_group + (size_t)(4 * c + 2 * dp) * 144, 288);
        }
        // a key group's V^T bytes are spread over its 128-key block: flush whole blocks
        const int sync_begin = group_begin * 16 / 128 * 128;
        const int sync_end = (group_end * 16 + 127) / 128 * 128;
        for (int part = 0; part < 2 * kv_heads; part++)
            l.tiles.sync_range_to_device_exact(((size_t)part * l.rows + sync_begin) * rb, (size_t)(sync_end - sync_begin) * rb);
        l.valid = end_row;
    }
};

} // namespace qwen3_5vl_bfp16
