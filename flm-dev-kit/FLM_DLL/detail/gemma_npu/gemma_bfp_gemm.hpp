// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#pragma once
/// \file gemma_bfp_gemm.hpp
/// \brief gemma3 prefill projections on the Q4_1 block-float kernel (FLM_Xclbin/Gemma3/dequant_mm_bfp16). README "Prefill on
///        the block-float kernel (P2)" has the layouts, the rounding and the numbers.

#include <immintrin.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

#include "npu_utils/npu_utils.hpp"

namespace gemma_npu_bfp {

constexpr uint32_t CORE_ROWS = 4;
constexpr uint32_t OUT_PER_CORE = 64;
constexpr uint32_t COLUMNS = 8;
constexpr uint32_t OUT_PER_PASS = OUT_PER_CORE * COLUMNS;   // 512
constexpr uint32_t K_PER_SLAB = 512;
constexpr size_t Q41_BLOCK_BYTES = 32 * 256 * 5 / 8;      // one 32 x 256 block: 5120

enum activation_t { ACT_NONE = 0, ACT_SILU = 1, ACT_GELU = 2, ACT_GLU_PAIR = 3 };

/// one build of the kernel: batch rows per core row, and where its RTP buffers landed (build/<type>/xclbins/rtp_addresses.txt)
struct variant_t {
    uint32_t rows_per_core;
    uint32_t ct_even;
    uint32_t act_even;
    uint32_t ct_odd;
    uint32_t act_odd;
    uint32_t pass_rows() const { return rows_per_core * CORE_ROWS; }
    size_t slab_bytes() const { return (size_t)rows_per_core * K_PER_SLAB * 9 / 8; }
};
constexpr variant_t VARIANT_M128 = {128, 53760, 53824, 61952, 62016};
constexpr variant_t VARIANT_M64 = {64, 40192, 55296, 45568, 45632};
constexpr variant_t VARIANT_M32 = {32, 51456, 14592, 37376, 37440};
/// indexed by the engine's build number: 0 = 512-row passes, 1 = 256, 2 = 128
constexpr variant_t VARIANTS[3] = {VARIANT_M128, VARIANT_M64, VARIANT_M32};
/// the 256- and 128-row builds of FLM_Xclbin/Gemma3/dequant_mm_bfp16_glu (acts 0-2 as above, plus ACT_GLU_PAIR): its product
/// buffers moved the RTPs
constexpr variant_t VARIANT_M64_GLU = {64, 56576, 9216, 49664, 49728};
constexpr variant_t VARIANT_M32_GLU = {32, 14592, 23552, 39424, 39488};

inline size_t x_bytes(size_t rows, size_t k) { return rows * k * 9 / 8; }
/// bytes of 512 output rows of a Q4_1 matrix with `din` inputs
inline size_t band_bytes(size_t din) { return (size_t)OUT_PER_PASS * din * 5 / 8; }

/// \brief One block of 8 bf16 values as the kernel reads it: the shared exponent, then 8 two's complement mantissas, each value
///        rounded half to even onto the grid 2^(e - 133) of the block's largest exponent e. When the largest value rounds up to
///        128 the block takes the next exponent. inf / nan become 0 and do not set the exponent.
inline void block8_rne(const uint16_t* v, uint8_t* out9) {
    unsigned max_exp = 0;
    for (int e = 0; e < 8; e++) {
        const unsigned exp = (v[e] >> 7) & 0xFFu;
        if (exp != 0xFFu && exp > max_exp) max_exp = exp;
    }
    for (unsigned shared = max_exp;; shared++) {
        bool fits = true;
        int8_t q[8];
        for (int e = 0; e < 8; e++) {
            const unsigned bits = v[e];
            const unsigned exp = (bits >> 7) & 0xFFu;
            if (exp == 0xFFu) { q[e] = 0; continue; }
            const unsigned m = exp ? (0x80u | (bits & 0x7Fu)) : (bits & 0x7Fu);
            const unsigned s = std::min(1u + (shared - exp), 15u);
            const unsigned mag = (m + (1u << (s - 1)) - 1u + ((m >> s) & 1u)) >> s;
            const bool negative = (bits & 0x8000u) != 0;
            if (!negative && mag > 127u) { fits = false; break; }
            q[e] = negative ? (int8_t)(-(int)mag) : (int8_t)mag;
        }
        if (!fits) continue;
        out9[0] = (uint8_t)shared;
        memcpy(out9 + 1, q, 8);
        return;
    }
}

/// largest 16-bit value of every 128-bit lane (8 values), copied to all 8 values of the lane
inline __m512i lane_max8(__m512i x) {
    __m512i m = _mm512_max_epu16(x, _mm512_srli_epi32(x, 16));
    m = _mm512_max_epu16(m, _mm512_shuffle_epi32(m, (_MM_PERM_ENUM)0xB1));
    m = _mm512_max_epu16(m, _mm512_shuffle_epi32(m, (_MM_PERM_ENUM)0x4E));
    const __m512i first_value = _mm512_broadcast_i32x4(_mm_setr_epi8(0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1));
    return _mm512_shuffle_epi8(m, first_value);
}

/// mantissa magnitudes of `m` (8-bit, implicit one included) on the grid of `shared`: round half to even after a right shift
/// of 1 + (shared - exponent), at most 15
inline __m512i magnitudes_rne(__m512i m, __m512i exponent, __m512i shared) {
    const __m512i one = _mm512_set1_epi16(1);
    const __m512i distance = _mm512_min_epu16(_mm512_subs_epu16(shared, exponent), _mm512_set1_epi16(14));
    const __m512i s = _mm512_add_epi16(distance, one);
    const __m512i half_minus_one = _mm512_sub_epi16(_mm512_sllv_epi16(one, _mm512_sub_epi16(s, one)), one);
    const __m512i lowest_kept = _mm512_and_si512(_mm512_srlv_epi16(m, s), one);
    return _mm512_srlv_epi16(_mm512_add_epi16(_mm512_add_epi16(m, half_minus_one), lowest_kept), s);
}

/// four rows of one k tile (`v`: 8 bf16 per row, one row per 128-bit lane) -> four blocks of 9 bytes at `out36`; the same
/// numbers as block8_rne
inline void blocks4_rne(__m512i v, uint8_t* out36) {
    const __m512i zero = _mm512_setzero_si512();
    const __m512i exponent = _mm512_and_si512(_mm512_srli_epi16(v, 7), _mm512_set1_epi16(0xFF));
    const __mmask32 special = _mm512_cmpeq_epi16_mask(exponent, _mm512_set1_epi16(0xFF));
    const __mmask32 normal = _mm512_test_epi16_mask(exponent, exponent);
    const __mmask32 negative = _mm512_movepi16_mask(v);
    const __m512i m = _mm512_or_si512(_mm512_and_si512(v, _mm512_set1_epi16(0x7F)),
                                      _mm512_maskz_mov_epi16(normal, _mm512_set1_epi16(0x80)));

    __m512i shared = lane_max8(_mm512_mask_mov_epi16(exponent, special, zero));
    __m512i mag = magnitudes_rne(m, exponent, shared);
    const __mmask32 overflow = _mm512_mask_cmpgt_epu16_mask(~negative & ~special, mag, _mm512_set1_epi16(127));
    if (overflow) {
        shared = _mm512_add_epi16(shared, lane_max8(_mm512_maskz_mov_epi16(overflow, _mm512_set1_epi16(1))));
        mag = magnitudes_rne(m, exponent, shared);
    }
    __m512i q = _mm512_mask_blend_epi16(negative, mag, _mm512_sub_epi16(zero, mag));
    q = _mm512_mask_mov_epi16(q, special, zero);

    alignas(64) uint16_t exps[32];
    alignas(32) uint8_t mants[32];
    _mm512_store_si512((__m512i*)exps, shared);
    _mm256_store_si256((__m256i*)mants, _mm512_cvtepi16_epi8(q));
    for (int r = 0; r < 4; r++) {
        out36[9 * r] = (uint8_t)exps[8 * r];
        memcpy(out36 + 9 * r + 1, mants + 8 * r, 8);
    }
}

/// four rows of one k tile: 8 bf16 values from each of `r0`..`r3`, one row per 128-bit lane
inline __m512i load_4_rows(const uint16_t* r0, const uint16_t* r1, const uint16_t* r2, const uint16_t* r3) {
    __m512i v = _mm512_castsi128_si512(_mm_loadu_si128((const __m128i*)r0));
    v = _mm512_inserti32x4(v, _mm_loadu_si128((const __m128i*)r1), 1);
    v = _mm512_inserti32x4(v, _mm_loadu_si128((const __m128i*)r2), 2);
    return _mm512_inserti32x4(v, _mm_loadu_si128((const __m128i*)r3), 3);
}

/// fp32 bits -> bf16 bits, round half to even (no nan in the mlp activations)
inline __m512i bf16_rne_from_f32(__m512 f) {
    const __m512i bits = _mm512_castps_si512(f);
    const __m512i lsb = _mm512_and_si512(_mm512_srli_epi32(bits, 16), _mm512_set1_epi32(1));
    return _mm512_srli_epi32(_mm512_add_epi32(_mm512_add_epi32(bits, _mm512_set1_epi32(0x7FFF)), lsb), 16);
}

inline uint16_t bf16_rne_scalar(float f) {
    uint32_t bits;
    memcpy(&bits, &f, 4);
    return (uint16_t)((bits + 0x7FFFu + ((bits >> 16) & 1u)) >> 16);
}

/// gate * up of four rows (16-bit lanes), each product rounded half to even to bf16
inline __m512i product_of_4_rows(__m512i a, __m512i b) {
    auto widen = [](__m256i half) { return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(half), 16)); };
    const __m256i lo = _mm512_cvtepi32_epi16(bf16_rne_from_f32(
        _mm512_mul_ps(widen(_mm512_castsi512_si256(a)), widen(_mm512_castsi512_si256(b)))));
    const __m256i hi = _mm512_cvtepi32_epi16(bf16_rne_from_f32(
        _mm512_mul_ps(widen(_mm512_extracti64x4_epi64(a, 1)), widen(_mm512_extracti64x4_epi64(b, 1)))));
    return _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
}

/// \brief Packs the bf16 matrix `a` [rows, k] (row pitch `ld` elements), or with GLU the product `a * b`, into the tile order the
///        kernel reads. For every block of m rows and every 512-wide k slab: 8 m tiles of 8 rows x 8 k, 72 bytes each, ordered
///        [k slice of 256 (2)] [16-row group (m / 16)] [k half of 128 (2)] [k tile (16)] [row tile in the group (2)].
///        Rows outside [row_begin, row_end) are written as zeros. Blocks of m rows x one slab run in parallel. Only the slabs
///        [slab_begin, slab_end) are written: a slab reads only its own 512 columns and owns its own bytes.
template <bool GLU>
inline void pack_tiles(uint8_t* dst, const uint16_t* a, const uint16_t* b, size_t row_begin, size_t row_end, size_t rows,
                       size_t k, size_t ld, const variant_t& var, int threads, size_t slab_begin = 0, size_t slab_end = SIZE_MAX) {
    const size_t m = var.rows_per_core;
    const size_t groups = m / 16;
    const size_t slabs = k / K_PER_SLAB;
    const size_t first_slab = slab_begin;
    const size_t slabs_packed = std::min(slab_end, slabs) - first_slab;
    const size_t slab_bytes = var.slab_bytes();
    const uint16_t zero_row[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    const long items = (long)((rows / m) * slabs_packed);

    #pragma omp parallel for schedule(static) num_threads(threads)
    for (long item = 0; item < items; item++) {
        const size_t blk = (size_t)item / slabs_packed;
        const size_t slab = first_slab + (size_t)item % slabs_packed;
        uint8_t* slab_out = dst + (blk * slabs + slab) * slab_bytes;
        for (size_t j = 0; j < 2; j++) for (size_t i = 0; i < groups; i++) for (size_t z = 0; z < 2; z++) {
            const size_t row0 = blk * m + i * 16 + z * 8;
            const size_t col0 = slab * K_PER_SLAB + j * 256;
            const uint16_t* ra[8];
            const uint16_t* rb[8];
            for (int r = 0; r < 8; r++) {
                const bool live = row0 + r >= row_begin && row0 + r < row_end;
                ra[r] = live ? a + (row0 + r) * ld + col0 : nullptr;
                rb[r] = (GLU && live) ? b + (row0 + r) * ld + col0 : nullptr;
            }
            uint8_t* out = slab_out + (((j * groups + i) * 32) * 2 + z) * 72;
            for (size_t t = 0; t < 32; t++, out += 144) {
                const uint16_t* pa[8];
                const uint16_t* pb[8];
                for (int r = 0; r < 8; r++) {
                    pa[r] = ra[r] ? ra[r] + t * 8 : zero_row;
                    pb[r] = rb[r] ? rb[r] + t * 8 : zero_row;
                }
                for (int half = 0; half < 2; half++) {
                    __m512i v4 = load_4_rows(pa[4 * half], pa[4 * half + 1], pa[4 * half + 2], pa[4 * half + 3]);
                    if constexpr (GLU) {
                        v4 = product_of_4_rows(v4, load_4_rows(pb[4 * half], pb[4 * half + 1], pb[4 * half + 2], pb[4 * half + 3]));
                    }
                    blocks4_rne(v4, out + 36 * half);
                }
            }
        }
    }
}

/// the runtime parameters of all 16 cores: k slabs per output pass (`k_slabs` 0: leave it) and the activation
inline void write_rtps(npu_sequence* seq, uint32_t k_slabs, int activation, const variant_t& var) {
    for (int row = 2; row < 6; row += 2) {
        for (uint32_t col = 0; col < COLUMNS; col++) {
            npu_tiles tile = get_tile(row, col);
            if (k_slabs) seq->rtp_write(tile, var.ct_even, k_slabs);
            seq->rtp_write(tile, var.act_even, activation);
        }
    }
    for (int row = 3; row < 6; row += 2) {
        for (uint32_t col = 0; col < COLUMNS; col++) {
            npu_tiles tile = get_tile(row, col);
            if (k_slabs) seq->rtp_write(tile, var.ct_odd, k_slabs);
            seq->rtp_write(tile, var.act_odd, activation);
        }
    }
}

/// every pass of Y[L, Dout] = X[L, Din] W^T into kernel argument `y_arg`, then a wait for every Y task still open; only the
/// 512-wide output bands [band_begin, band_end) (Y keeps its row pitch Dout)
inline void emit_passes(npu_sequence* seq, uint32_t L, uint32_t Din, uint32_t Dout, size_t weight_offset, size_t band_stride,
                        int y_arg, const variant_t& var, uint32_t band_begin = 0, uint32_t band_end = UINT32_MAX) {
    const npu_tiles IT[8] = {IT0, IT1, IT2, IT3, IT4, IT5, IT6, IT7};   // not static: a static local of an inline function is one object per process
    assert(L % var.pass_rows() == 0 && Din % K_PER_SLAB == 0 && Dout % OUT_PER_PASS == 0);

    const uint32_t k_slabs = Din / K_PER_SLAB;
    const uint32_t row_passes = L / var.pass_rows();
    const uint32_t first_band = band_begin;
    const uint32_t bands = std::min(band_end, Dout / OUT_PER_PASS) - first_band;
    const uint32_t x_block_bytes = (uint32_t)(k_slabs * var.slab_bytes());
    const uint32_t w_group_bytes = (uint32_t)((size_t)OUT_PER_CORE * Din * 5 / 8);
    const uint32_t m = var.rows_per_core;

    for (uint32_t i = 0; i < row_passes; i++) {
        for (uint32_t j = first_band; j < first_band + bands; j++) {
            const uint32_t round = i * bands + (j - first_band);
            const uint32_t bd_set = (round % 2) * 8;
            const size_t y_offset = (size_t)i * var.pass_rows() * Dout + (size_t)j * OUT_PER_PASS;
            const size_t w_band = weight_offset + (size_t)j * band_stride;

            const npu_bd_id y_bd_lo = npu_bd_id(0 + bd_set);
            const npu_bd_id y_bd_hi = npu_bd_id(3 + bd_set);
            const npu_bd_id x_bd = npu_bd_id(1 + bd_set);
            const npu_bd_id w_bd_lo = npu_bd_id(2 + bd_set);
            const npu_bd_id w_bd_hi = npu_bd_id(4 + bd_set);

            for (uint32_t c = 0; c < 4; c++) {
                seq->npu_dma_memcpy_nd(sizeof(char), 2, MM2S, IT[c], w_bd_lo, it_channel_1,
                    {0, 0, 0, (uint32_t)(w_band + (size_t)c * w_group_bytes)},
                    {1, 1, 1, w_group_bytes}, {0, 0, 0, 1}, -1, 0, false, aggressive_cache);
                seq->npu_dma_memcpy_nd(sizeof(char), 2, MM2S, IT[c + 4], w_bd_hi, it_channel_1,
                    {0, 0, 0, (uint32_t)(w_band + (size_t)(c + 4) * w_group_bytes)},
                    {1, 1, 1, w_group_bytes}, {0, 0, 0, 1}, -1, 0, false, aggressive_cache);
                seq->npu_dma_memcpy_nd(2, y_arg, S2MM, IT[c], y_bd_lo, it_channel_0,
                    {0, 0, 0, (uint32_t)(y_offset + (size_t)c * m * Dout)},
                    {1, 1, m, OUT_PER_CORE * 4}, {0, 0, Dout, 1}, -1, 0, true);
                seq->npu_dma_memcpy_nd(2, y_arg, S2MM, IT[c + 4], y_bd_hi, it_channel_0,
                    {0, 0, 0, (uint32_t)(y_offset + (size_t)c * m * Dout + OUT_PER_CORE * 4)},
                    {1, 1, m, OUT_PER_CORE * 4}, {0, 0, Dout, 1}, -1, 0, true);
                seq->npu_dma_memcpy_nd(1, 1, MM2S, IT[2 * c], x_bd, it_channel_0,
                    {0, 0, 0, (uint32_t)((size_t)(i * CORE_ROWS + c) * x_block_bytes)},
                    {1, 1, 1, x_block_bytes}, {0, 0, 0, 1}, -1, 0, false);
            }
            if (round > 0) {
                for (int r = 0; r < 4; r++) {
                    seq->npu_dma_wait(IT[r], S2MM, it_channel_0);
                    seq->npu_dma_wait(IT[r + 4], S2MM, it_channel_0);
                }
            }
        }
    }
    for (int r = 0; r < 4; r++) {
        seq->npu_dma_wait(IT[r], S2MM, it_channel_0);
        seq->npu_dma_wait(IT[r + 4], S2MM, it_channel_0);
    }
}

/// \brief The control sequence of one projection Y[L, Dout] = act(X[L, Din] W^T): X is kernel argument 1, Y argument 0, the layer
///        weight buffer argument 2. `weight_offset` is the byte offset of the matrix in it, `band_stride` the bytes between its
///        512-row bands (band_bytes(Din) for a plain matrix; twice that for up and gate, which alternate band by band).
///        Every Y task issues a token and every token is waited; the X and W reads issue none (they are done before the last Y).
inline void generate_sequence(npu_sequence* seq, uint32_t L, uint32_t Din, uint32_t Dout, size_t weight_offset, size_t band_stride,
                              int activation, const variant_t& var) {
    seq->clear_cmds();
    write_rtps(seq, Din / K_PER_SLAB, activation, var);
    emit_passes(seq, L, Din, Dout, weight_offset, band_stride, 0, var);
    seq->cmds2seq();
}

/// \brief up (no activation) into argument 0, then gate (GELU) into argument 3, in one run. The cores read the activation once a
///        pass, after its last k slab and before its Y: once every up Y has arrived they wait for the next pass's data, which
///        comes only after the GELU write (README "Up and gate in one run"). Only the output bands [band_begin, band_end).
inline void generate_upgate_sequence(npu_sequence* seq, uint32_t L, uint32_t Din, uint32_t Dout, size_t up_offset,
                                     size_t gate_offset, size_t band_stride, const variant_t& var, uint32_t band_begin = 0,
                                     uint32_t band_end = UINT32_MAX) {
    seq->clear_cmds();
    write_rtps(seq, Din / K_PER_SLAB, ACT_NONE, var);
    emit_passes(seq, L, Din, Dout, up_offset, band_stride, 0, var, band_begin, band_end);
    write_rtps(seq, 0, ACT_GELU, var);
    emit_passes(seq, L, Din, Dout, gate_offset, band_stride, 3, var, band_begin, band_end);
    seq->cmds2seq();
}

/// \brief gelu(gate) * up on the array (ACT_GLU_PAIR, _glu builds only): the bf16 product [L, I] into argument 0, X argument 1,
///        the weights argument 2. Up band j is at up_offset + j band_stride, gate band j `gate_delta` bytes after it. One kernel
///        call per row pass and 512-channel band: pass A reads column c's up and gate blocks of channels 512 j + 64 c + [0, 32),
///        pass B those of [32, 64) and writes the 64 products like a plain pass's Y (README of
///        FLM_Xclbin/Gemma3/dequant_mm_bfp16_glu, "GLU pair"). BD set = pass number % 4, so a set is written again only after
///        its pair's Y was waited. Only the bands [band_begin, band_end).
inline void generate_glu_sequence(npu_sequence* seq, uint32_t L, uint32_t Din, uint32_t I, size_t up_offset, size_t gate_delta,
                                  size_t band_stride, const variant_t& var, uint32_t band_begin = 0, uint32_t band_end = UINT32_MAX) {
    const npu_tiles IT[8] = {IT0, IT1, IT2, IT3, IT4, IT5, IT6, IT7};
    assert(L % var.pass_rows() == 0 && Din % K_PER_SLAB == 0 && I % OUT_PER_PASS == 0);

    const uint32_t row_passes = L / var.pass_rows();
    const uint32_t first_band = band_begin;
    const uint32_t bands = std::min(band_end, I / OUT_PER_PASS) - first_band;
    const uint32_t x_block_bytes = (uint32_t)(Din / K_PER_SLAB * var.slab_bytes());
    const uint32_t w_group_bytes = (uint32_t)((size_t)OUT_PER_CORE * Din * 5 / 8);
    const uint32_t block_bytes = (uint32_t)Q41_BLOCK_BYTES;
    const uint32_t m = var.rows_per_core;

    seq->clear_cmds();
    write_rtps(seq, Din / K_PER_SLAB, ACT_GLU_PAIR, var);

    auto wait_y = [&]() {
        for (int r = 0; r < 4; r++) {
            seq->npu_dma_wait(IT[r], S2MM, it_channel_0);
            seq->npu_dma_wait(IT[r + 4], S2MM, it_channel_0);
        }
    };
    auto pass = [&](uint32_t i, uint32_t j, uint32_t half, uint32_t pass_number) {
        const uint32_t base = (pass_number % 4) * 4;
        const size_t w_half = up_offset + (size_t)j * band_stride + (size_t)half * block_bytes;
        for (uint32_t c = 0; c < COLUMNS; c++) {
            // [k block, 2 blocks apart][up, gate][one 5120-byte block as 4 x 1280: a dimension holds at most 1023 words]
            seq->npu_dma_memcpy_nd(sizeof(char), 2, MM2S, IT[c], npu_bd_id(base + 2), it_channel_1,
                {0, 0, 0, (uint32_t)(w_half + (size_t)c * w_group_bytes)},
                {Din / 256, 2, 4, block_bytes / 4}, {2 * block_bytes, (uint32_t)gate_delta, block_bytes / 4, 1},
                -1, 0, false, aggressive_cache);
        }
        for (uint32_t c = 0; c < 4; c++) {
            seq->npu_dma_memcpy_nd(1, 1, MM2S, IT[2 * c], npu_bd_id(base + 1), it_channel_0,
                {0, 0, 0, (uint32_t)((size_t)(i * CORE_ROWS + c) * x_block_bytes)},
                {1, 1, 1, x_block_bytes}, {0, 0, 0, 1}, -1, 0, false);
        }
        if (half == 0) return;
        const size_t y_offset = (size_t)i * var.pass_rows() * I + (size_t)j * OUT_PER_PASS;
        for (uint32_t c = 0; c < 4; c++) {
            seq->npu_dma_memcpy_nd(2, 0, S2MM, IT[c], npu_bd_id(base + 0), it_channel_0,
                {0, 0, 0, (uint32_t)(y_offset + (size_t)c * m * I)},
                {1, 1, m, OUT_PER_CORE * 4}, {0, 0, I, 1}, -1, 0, true);
            seq->npu_dma_memcpy_nd(2, 0, S2MM, IT[c + 4], npu_bd_id(base + 0), it_channel_0,
                {0, 0, 0, (uint32_t)(y_offset + (size_t)c * m * I + OUT_PER_CORE * 4)},
                {1, 1, m, OUT_PER_CORE * 4}, {0, 0, I, 1}, -1, 0, true);
        }
    };
    for (uint32_t i = 0; i < row_passes; i++) {
        for (uint32_t j = first_band; j < first_band + bands; j++) {
            const uint32_t pair = i * bands + (j - first_band);
            pass(i, j, 0, 2 * pair);
            if (pair > 0) wait_y();
            pass(i, j, 1, 2 * pair + 1);
        }
    }
    wait_y();
    seq->cmds2seq();
}

/// \brief Weight (n, kk) of a Q4_1 matrix in the layer buffer as the engine laid it out (reorder_cpy, two 32-row blocks
///        interleaved), dequantized exactly in fp32: d q + m. For the accuracy check only.
inline float q41_weight(const uint8_t* matrix, size_t band_stride, size_t din, size_t n, size_t kk) {
    const size_t band = n / OUT_PER_PASS;
    const size_t row_in_band = n % OUT_PER_PASS;
    const size_t row_block = row_in_band / 32;
    const size_t r = row_in_band % 32;
    const size_t blocks_per_row = din / 256;
    const size_t block = (row_block / 2) * blocks_per_row * 2 + (kk / 256) * 2 + (row_block % 2);
    const uint8_t* blk = matrix + band * band_stride + block * Q41_BLOCK_BYTES;
    const size_t c = kk % 256;
    const size_t g = c / 32;
    uint16_t d_bits, m_bits;
    memcpy(&d_bits, blk + (g * 32 + r) * 2, 2);
    memcpy(&m_bits, blk + 512 + (g * 32 + r) * 2, 2);
    const uint32_t d32 = (uint32_t)d_bits << 16, m32 = (uint32_t)m_bits << 16;
    float d, mn;
    memcpy(&d, &d32, 4);
    memcpy(&mn, &m32, 4);
    const size_t plane = r / 16, sub = r % 16;
    const uint8_t byte = blk[1024 + plane * 2048 + c * 8 + sub / 2];
    const float q = (float)((byte >> ((sub % 2) * 4)) & 0xF);
    return std::fma(q, d, mn);
}

}  // namespace gemma_npu_bfp
