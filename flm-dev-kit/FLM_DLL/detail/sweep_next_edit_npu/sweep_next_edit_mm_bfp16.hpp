// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file sweep_next_edit_mm_bfp16.hpp
/// \brief The prefill projections on mm_bfp16.xclbin (FLM_Xclbin/MiniCPM_V_BF16/bfp16_mm): Y = X W^T, both operands bfp16
///        (8 values share one exponent), fp32 sums, bf16 out. See the engine README, "Prefill".
///
/// sne_mm is a copy of the kernel unit's host/seq_gen.hpp and host/pack_bfp16.hpp, taken from the MiniCPM-V BF16 engine
/// (engines do not share headers with inline functions); keep it in sync with the kernel. sne_q80 is the MiniCPM-V Q8_0
/// engine's host Q8_0 -> bf16 (the same package block layout).
#ifndef __SWEEP_NEXT_EDIT_MM_BFP16_HPP__
#define __SWEEP_NEXT_EDIT_MM_BFP16_HPP__
#pragma once
#include <algorithm>
#include <bit>
#include <cassert>
#include <cstdio>
#include <cmath>
#include <cstring>
#include <map>
#include <memory>
#include <string>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

#include <omp.h>
#include "npu_utils/npu_utils.hpp"
#include "tensor_utils/q4_npu_eXpress.hpp"
#include "weight_desc.hpp"

inline int sne_host_threads() {
    static const int nt = [] {
        int n = omp_get_max_threads();
        const int cores = (int)std::thread::hardware_concurrency() / 2;
        if (cores > 0 && n > cores) n = cores;
        return std::max(n, 1);
    }();
    return nt;
}

namespace sne_mm {

static constexpr uint32_t CT_RTP_ADDR = 58112;
static constexpr uint32_t X_BLOCK_WORDS = 576;
static constexpr uint32_t W_HALF_WORDS = 2336;
static constexpr uint32_t W_CHUNK_WORDS = 2 * W_HALF_WORDS;
static constexpr uint32_t ROUND_ROWS = 256, BLOCK_COLS = 1024, COLUMNS = 8, CORE_ROWS = 4;
static constexpr uint32_t MAX_ROUNDS = 31;
static constexpr uint32_t KC_DOUBLE = 12, KC_SINGLE = 24;

static constexpr uint32_t MT_BD_BASE = 0xA0000, MT_BD_STRIDE = 0x20, MT_LOCK_BASE = 0xC0000, MT_LOCK_STRIDE = 0x10;
static constexpr uint32_t MT_OWN_WORDS = 0x80000 / 4, MT_OWN_LOCK = 64;
static constexpr uint32_t MT_PANEL_ADDR[2] = {65536, 294912};
static constexpr uint32_t MT_S2MM0_BD[2] = {20, 21}, MT_LO_BD[2] = {22, 23}, MT_HI_BD[2] = {44, 45};
static constexpr uint32_t MT_PANEL_PROD[2] = {8, 9}, MT_PANEL_CONS[2] = {10, 11};
static constexpr uint32_t MT_S2MM0_QUEUE = 0xA0604, MT_MM2S0_QUEUE = 0xA0634, MT_MM2S1_QUEUE = 0xA063C;
static constexpr uint32_t MT_RING_FREE = 8, MT_RING_LO = 10, MT_RING_HI = 11;
static constexpr uint32_t MT_CHUNK_LO[2] = {8, 9}, MT_CHUNK_HI[2] = {10, 11};
static constexpr uint32_t MT_LO_PANEL_BD[2] = {18, 19}, MT_HI_PANEL_BD[2] = {46, 47};
static constexpr uint32_t MAX_QUEUE_REPEAT = 256;

inline uint32_t mt_lock_word(uint32_t acq_id, int acq_ge, uint32_t rel_id, int rel_val) {
    return (1u << 31) | ((uint32_t)(rel_val & 0x7F) << 24) | ((MT_OWN_LOCK + rel_id) << 16) | (1u << 15) |
           ((uint32_t)(-acq_ge & 0x7F) << 8) | (MT_OWN_LOCK + acq_id);
}
inline uint32_t mt_release_word(uint32_t rel_id, int rel_val) {
    return (1u << 31) | ((uint32_t)(rel_val & 0x7F) << 24) | ((MT_OWN_LOCK + rel_id) << 16);
}
inline uint32_t mt_acquire_word(uint32_t acq_id, int acq_ge) {
    return (1u << 31) | (1u << 15) | ((uint32_t)(-acq_ge & 0x7F) << 8) | (MT_OWN_LOCK + acq_id);
}
inline uint32_t mt_dim(uint32_t wrap, uint32_t stride) { return (wrap << 17) | (stride - 1); }
inline uint32_t mt_iter(uint32_t wrap, uint32_t stride) { return ((wrap - 1) << 17) | (stride - 1); }

struct call_t {
    uint32_t rounds;
    uint32_t kc;
    uint32_t nb;
    uint32_t ldy;
    uint32_t act;
    size_t x_words = 0;
    size_t w_words = 0;
    size_t y_elems = 0;
    cache_flag_t x_cache = normal_cache;
    bool stream = false;
    bool hybrid = true;
};

inline bool streams(const call_t& c) { return c.stream || c.kc > KC_SINGLE; }
inline bool hybrids(const call_t& c) { return c.hybrid && !streams(c) && c.kc <= KC_DOUBLE; }

inline size_t x_bytes(uint32_t m_pad, uint32_t K) { return (size_t)m_pad / 16 * (K / 128) * X_BLOCK_WORDS * 4; }
inline size_t w_bytes(uint32_t N, uint32_t K) { return (size_t)N / 128 * (K / 128) * W_CHUNK_WORDS * 4; }

/// Arguments: 0 = y (bf16), 1 = x (bfp16), 2 = w (bfp16 + bias). The unit's gen_gemm, unchanged.
inline void gen_gemm(npu_sequence* seq, const call_t& c) {
    static constexpr npu_tiles IT[8] = {IT0, IT1, IT2, IT3, IT4, IT5, IT6, IT7};
    assert(c.rounds >= 1 && c.rounds <= MAX_ROUNDS);
    const bool stream = streams(c);
    assert(c.kc >= 1 && c.nb >= 1);
    assert(!stream || (c.kc % 4 == 0 && c.kc * c.rounds <= MAX_QUEUE_REPEAT));
    assert((uint64_t)16 * c.kc * X_BLOCK_WORDS <= (1u << 20));
    assert(c.ldy % 2 == 0 && c.ldy >= BLOCK_COLS * c.nb);
    assert((uint64_t)128 * c.ldy <= (1u << 20));
    const uint32_t R = c.rounds, KC = c.kc;
    const bool two_panels = !stream && KC <= KC_DOUBLE, hybrid = hybrids(c);
    const uint32_t panel_words = KC * W_CHUNK_WORDS;
    const uint32_t slots = (KC * R) % 8 == 0 ? 8 : 4;

    seq->clear_cmds();
    for (int row = 2; row < 6; row++)
        for (uint32_t col = 0; col < COLUMNS; col++) {
            const npu_tiles t = get_tile(row, col);
            seq->rtp_write(t, CT_RTP_ADDR, KC);
            seq->rtp_write(t, CT_RTP_ADDR + 4, R * c.nb);
            seq->rtp_write(t, CT_RTP_ADDR + 8, c.act);
        }

    auto bd_word = [](uint32_t bd, uint32_t w) { return MT_BD_BASE + MT_BD_STRIDE * bd + 4 * w; };
    for (uint32_t col = 0; col < COLUMNS; col++) {
        const npu_tiles mt = get_tile(1, col);
        if (stream) {
            seq->rtp_write(mt, MT_LOCK_BASE + MT_LOCK_STRIDE * MT_RING_FREE, slots);
            seq->rtp_write(mt, MT_LOCK_BASE + MT_LOCK_STRIDE * MT_RING_LO, 0);
            seq->rtp_write(mt, MT_LOCK_BASE + MT_LOCK_STRIDE * MT_RING_HI, 0);
            const uint32_t base = MT_OWN_WORDS + MT_PANEL_ADDR[0] / 4, it = mt_iter(slots, W_CHUNK_WORDS);
            const uint32_t fill[8] = {W_CHUNK_WORDS, base, 0, 0, 0, 0, it, mt_lock_word(MT_RING_FREE, 1, MT_RING_LO, 1)};
            const uint32_t lo[8] = {W_HALF_WORDS, base, 0, 0, 0, 0, it, mt_lock_word(MT_RING_LO, 1, MT_RING_HI, 1)};
            const uint32_t hi[8] = {W_HALF_WORDS, base + W_HALF_WORDS, 0, 0, 0, 0, it, mt_lock_word(MT_RING_HI, 1, MT_RING_FREE, 1)};
            for (uint32_t w = 0; w < 8; w++) {
                seq->rtp_write(mt, bd_word(MT_S2MM0_BD[0], w), fill[w]);
                seq->rtp_write(mt, bd_word(MT_LO_BD[0], w), lo[w]);
                seq->rtp_write(mt, bd_word(MT_HI_BD[0], w), hi[w]);
            }
            continue;
        }
        if (hybrid) {
            for (uint32_t b = 0; b < 2; b++) {
                seq->rtp_write(mt, MT_LOCK_BASE + MT_LOCK_STRIDE * MT_CHUNK_LO[b], 0);
                seq->rtp_write(mt, MT_LOCK_BASE + MT_LOCK_STRIDE * MT_CHUNK_HI[b], 0);
                const uint32_t base = MT_OWN_WORDS + MT_PANEL_ADDR[b] / 4, it = mt_iter(KC, W_CHUNK_WORDS);
                const uint32_t fill[8] = {W_CHUNK_WORDS, base, 0, 0, 0, 0, it, mt_release_word(MT_CHUNK_LO[b], 1)};
                const uint32_t lo[8] = {W_HALF_WORDS, base, 0, 0, 0, 0, it, mt_lock_word(MT_CHUNK_LO[b], 1, MT_CHUNK_HI[b], 1)};
                const uint32_t hi[8] = {W_HALF_WORDS, base + W_HALF_WORDS, 0, 0, 0, 0, it, mt_acquire_word(MT_CHUNK_HI[b], 1)};
                for (uint32_t w = 0; w < 8; w++) {
                    seq->rtp_write(mt, bd_word(MT_S2MM0_BD[b], w), fill[w]);
                    seq->rtp_write(mt, bd_word(MT_LO_BD[b], w), lo[w]);
                    seq->rtp_write(mt, bd_word(MT_HI_BD[b], w), hi[w]);
                }
                for (uint32_t h = 0; h < 2 && R > 1; h++) {
                    const uint32_t send[8] = {KC * W_HALF_WORDS, base + h * W_HALF_WORDS,
                                              mt_dim(584, 1), mt_dim(4, 584), mt_dim(KC, W_CHUNK_WORDS), 0, 0, 1u << 31};
                    const uint32_t bd = h ? MT_HI_PANEL_BD[b] : MT_LO_PANEL_BD[b];
                    for (uint32_t w = 0; w < 8; w++) seq->rtp_write(mt, bd_word(bd, w), send[w]);
                }
            }
            continue;
        }
        for (uint32_t b = 0; b < (two_panels ? 2u : 1u); b++) {
            seq->rtp_write(mt, MT_LOCK_BASE + MT_LOCK_STRIDE * MT_PANEL_PROD[b], 2 * R);
            seq->rtp_write(mt, MT_LOCK_BASE + MT_LOCK_STRIDE * MT_PANEL_CONS[b], 0);
            const uint32_t base = MT_OWN_WORDS + MT_PANEL_ADDR[b] / 4;
            const uint32_t fill[8] = {panel_words, base, 0, 0, 0, 0, 0,
                                      mt_lock_word(MT_PANEL_PROD[b], 2 * (int)R, MT_PANEL_CONS[b], 2 * (int)R)};
            for (uint32_t w = 0; w < 8; w++) seq->rtp_write(mt, bd_word(MT_S2MM0_BD[b], w), fill[w]);
            for (uint32_t h = 0; h < 2; h++) {
                const uint32_t send[8] = {KC * W_HALF_WORDS, base + h * W_HALF_WORDS,
                                          mt_dim(584, 1), mt_dim(4, 584), mt_dim(KC, W_CHUNK_WORDS), 0, 0,
                                          mt_lock_word(MT_PANEL_CONS[b], 1, MT_PANEL_PROD[b], 1)};
                const uint32_t bd = h ? MT_HI_BD[b] : MT_LO_BD[b];
                for (uint32_t w = 0; w < 8; w++) seq->rtp_write(mt, bd_word(bd, w), send[w]);
            }
        }
    }

    for (uint32_t j = 0; j < c.nb; j++) {
        const uint32_t b = two_panels ? (j & 1) : 0;
        const uint32_t o = (j & 1) * 4;
        const uint32_t fills = stream ? KC * R : hybrid ? KC : 1, sends = stream ? KC * R : hybrid ? KC : R;
        for (uint32_t col = 0; col < COLUMNS; col++) {
            const npu_tiles mt = get_tile(1, col);
            seq->rtp_write(mt, MT_S2MM0_QUEUE, ((fills - 1) << 16) | MT_S2MM0_BD[b]);
            seq->rtp_write(mt, MT_MM2S0_QUEUE, ((sends - 1) << 16) | MT_LO_BD[b]);
            seq->rtp_write(mt, MT_MM2S1_QUEUE, ((sends - 1) << 16) | MT_HI_BD[b]);
            if (hybrid && R > 1) {
                seq->rtp_write(mt, MT_MM2S0_QUEUE, ((R - 2) << 16) | MT_LO_PANEL_BD[b]);
                seq->rtp_write(mt, MT_MM2S1_QUEUE, ((R - 2) << 16) | MT_HI_PANEL_BD[b]);
            }
        }
        for (uint32_t col = 0; col < COLUMNS; col++) {
            seq->npu_dma_memcpy_nd(4, 2, MM2S, IT[col], npu_bd_id(0 + o), it_channel_0,
                {0, 0, 0, (uint32_t)(c.w_words + ((size_t)j * COLUMNS + col) * panel_words)},
                {stream ? R : 1, 1, 1, panel_words}, {0, 0, 0, 1}, -1, 0, false, aggressive_cache);
            seq->npu_dma_memcpy_nd(4, 0, S2MM, IT[col], npu_bd_id(2 + o), it_channel_0,
                {0, 0, 0, (uint32_t)((c.y_elems + (size_t)j * BLOCK_COLS + 128 * col) / 2)},
                {R, 1, ROUND_ROWS, 64}, {128 * c.ldy, 0, c.ldy / 2, 1}, -1, 0, true);
        }
        for (uint32_t r = 0; r < CORE_ROWS; r++) {
            seq->npu_dma_memcpy_nd(4, 1, MM2S, IT[r], npu_bd_id(1 + o), it_channel_1,
                {0, 0, 0, (uint32_t)(c.x_words + (size_t)4 * r * KC * X_BLOCK_WORDS)},
                {R, KC, 4, X_BLOCK_WORDS}, {16 * KC * X_BLOCK_WORDS, X_BLOCK_WORDS, KC * X_BLOCK_WORDS, 1},
                -1, 0, false, c.x_cache);
        }
        if (j > 0)
            for (uint32_t col = 0; col < COLUMNS; col++) seq->npu_dma_wait(IT[col], S2MM, it_channel_0);
    }
    for (uint32_t col = 0; col < COLUMNS; col++) seq->npu_dma_wait(IT[col], S2MM, it_channel_0);
    seq->cmds2seq();
}

/// The unit's encode_block: 8 bf16 -> 9 B (shared exponent + 8 int8 mantissas), round to nearest even.
inline void encode_block(uint8_t* out, const uint16_t* v) {
    int ex[8], mx = 0;
    for (int i = 0; i < 8; i++) { ex[i] = (v[i] >> 7) & 0xFF; if (ex[i] > mx) mx = ex[i]; }
    out[0] = (uint8_t)mx;
    for (int i = 0; i < 8; i++) {
        int32_t mag = (int32_t)(((uint32_t)v[i] & 0x7Fu) << 16);
        if (ex[i]) mag |= 0x800000;
        const int32_t s = (v[i] & 0x8000u) ? -mag : mag;
        int sh = 17 + mx - ex[i]; if (sh > 31) sh = 31;
        int32_t q = s >> sh;
        const int32_t rem = s - (int32_t)((uint32_t)q << sh), half = 1 << (sh - 1);
        if (rem > half || (rem == half && (q & 1))) q++;
        if (q > 127) q = 127;
        out[1 + i] = (uint8_t)(int8_t)q;
    }
}

/// encode_block for 16 bf16 at once (two blocks), the same integer steps per lane
inline void encode2(uint8_t* o0, uint8_t* o1, const uint16_t* v) {
    const __m512i one = _mm512_set1_epi32(1);
    const __m512i u = _mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)v));
    const __m512i ex = _mm512_and_si512(_mm512_srli_epi32(u, 7), _mm512_set1_epi32(0xFF));
    const __m512i x1 = _mm512_set_epi32(14, 15, 12, 13, 10, 11, 8, 9, 6, 7, 4, 5, 2, 3, 0, 1);
    const __m512i x2 = _mm512_set_epi32(13, 12, 15, 14, 9, 8, 11, 10, 5, 4, 7, 6, 1, 0, 3, 2);
    const __m512i x4 = _mm512_set_epi32(11, 10, 9, 8, 15, 14, 13, 12, 3, 2, 1, 0, 7, 6, 5, 4);
    __m512i mx = _mm512_max_epi32(ex, _mm512_permutexvar_epi32(x1, ex));
    mx = _mm512_max_epi32(mx, _mm512_permutexvar_epi32(x2, mx));
    mx = _mm512_max_epi32(mx, _mm512_permutexvar_epi32(x4, mx));
    __m512i mag = _mm512_slli_epi32(_mm512_and_si512(u, _mm512_set1_epi32(0x7F)), 16);
    mag = _mm512_mask_or_epi32(mag, _mm512_test_epi32_mask(ex, ex), mag, _mm512_set1_epi32(0x800000));
    const __m512i s = _mm512_mask_sub_epi32(mag, _mm512_test_epi32_mask(u, _mm512_set1_epi32(0x8000)), _mm512_setzero_si512(), mag);
    const __m512i sh = _mm512_min_epi32(_mm512_sub_epi32(_mm512_add_epi32(mx, _mm512_set1_epi32(17)), ex), _mm512_set1_epi32(31));
    __m512i q = _mm512_srav_epi32(s, sh);
    const __m512i rem = _mm512_sub_epi32(s, _mm512_sllv_epi32(q, sh));
    const __m512i half = _mm512_sllv_epi32(one, _mm512_sub_epi32(sh, one));
    const __mmask16 up = _mm512_cmpgt_epi32_mask(rem, half) | (_mm512_cmpeq_epi32_mask(rem, half) & _mm512_test_epi32_mask(q, one));
    q = _mm512_min_epi32(_mm512_mask_add_epi32(q, up, q, one), _mm512_set1_epi32(127));
    alignas(16) uint8_t qb[16], eb[16];
    _mm_store_si128((__m128i*)qb, _mm512_cvtepi32_epi8(q));
    _mm_store_si128((__m128i*)eb, _mm512_cvtepi32_epi8(mx));
    o0[0] = eb[0];
    std::memcpy(o0 + 1, qb, 8);
    o1[0] = eb[8];
    std::memcpy(o1 + 1, qb + 8, 8);
}

inline float block_value(const uint8_t* blk, int i) { return std::ldexp((float)(int8_t)blk[1 + i], (int)blk[0] - 133); }

/// byte offset of row r's 8 values (k = 8 k8 ..) in the packed X
inline size_t x_block_offset(size_t r, uint32_t k8, uint32_t KC) {
    const uint32_t kc = k8 / 16, kt = k8 % 16;
    return ((r / 16) * KC + kc) * X_BLOCK_WORDS * 4 + kt * 144 + ((r % 16) / 8) * 72 + (r % 8) * 9;
}

/// byte offset of output column n's 8 weights (k = 8 k8 ..) in the packed W
inline size_t w_block_offset(uint32_t n, uint32_t k8, uint32_t KC) {
    const uint32_t nb = n / 1024, col = (n / 128) % 8, h = (n / 64) % 2, jp = (n / 16) % 4, j = (n / 8) % 2, c8 = n % 8;
    const uint32_t kc = k8 / 16, kt = k8 % 16;
    return ((((size_t)nb * 8 + col) * KC + kc) * 2 + h) * W_HALF_WORDS * 4 + ((jp * 16 + kt) * 2 + j) * 72 + c8 * 9;
}

/// W [N][K] row-major bf16 -> the unit's weight layout, zero bias
inline void pack_w(uint8_t* dst, const uint16_t* w, uint32_t N, uint32_t K) {
    const uint32_t KC = K / 128;
    const size_t half_bytes = W_HALF_WORDS * 4;
    #pragma omp parallel for num_threads(sne_host_threads()) schedule(static)
    for (int n = 0; n < (int)N; n++) {
        for (uint32_t k8 = 0; k8 < K / 8; k8++) encode_block(dst + w_block_offset(n, k8, KC), w + (size_t)n * K + 8 * k8);
        const uint32_t nb = n / 1024, col = (n / 128) % 8, h = (n / 64) % 2;
        for (uint32_t kc = 0; kc < KC; kc++) {
            uint8_t* chunk = dst + ((((size_t)nb * 8 + col) * KC + kc) * 2 + h) * half_bytes;
            std::memset(chunk + 9216 + 2 * (n % 64), 0, 2);
        }
    }
}

}  // namespace sne_mm

namespace sne_q80 {

/// bytes of one 32 x 256 Q8_0 block of model.q4nx: bf16 scales [8][32], then int8 values column major over the 32 rows
inline size_t q80_block_bytes() { return get_quantization_byte_size((size_t)QXNX_ROW_BLOCK_SIZE * QXNX_COL_BLOCK_SIZE, flm_q80); }

/// @brief shift a positive integer right by `shift` bits, rounding to nearest even
inline uint32_t shift_right_rne(uint32_t v, int shift){
    if (shift <= 0) return v << -shift;
    const uint32_t kept = v >> shift;
    const uint32_t rest = v & ((1u << shift) - 1);
    const uint32_t half = 1u << (shift - 1);
    const bool round_up = rest > half || (rest == half && (kept & 1u));
    return kept + (round_up ? 1u : 0u);
}

/// @brief bf16 bits of q * d, rounded to nearest even, in integer math only (exact for bf16 denormal scales whatever
///        the FPU's flush-to-zero mode is)
inline uint16_t q80_value_bf16(int8_t q, uint16_t d_bits){
    const uint32_t d_exp = (d_bits >> 7) & 0xFFu;
    const uint32_t d_mant = d_bits & 0x7Fu;
    const uint16_t sign = (uint16_t)((d_bits & 0x8000u) ^ (q < 0 ? 0x8000u : 0u));
    const uint32_t d_significand = d_exp ? (d_mant | 0x80u) : d_mant;
    const uint32_t product = (uint32_t)(q < 0 ? -q : q) * d_significand;
    if (product == 0) return sign;
    // d = d_significand * 2^(d_field - 134), with d_field = 1 for denormals; a bf16 result is significand * 2^(field - 134)
    const int d_field = d_exp ? (int)d_exp : 1;
    const int top_bit = (int)std::bit_width(product) - 1;
    const int result_field = d_field + top_bit - 7;
    if (result_field >= 1) {
        uint32_t significand = shift_right_rne(product, top_bit - 7);
        int field = result_field;
        if (significand == 0x100u) { significand >>= 1; field++; }
        if (field >= 0xFF) return (uint16_t)(sign | 0x7F80u);
        return (uint16_t)(sign | (uint32_t)field << 7 | (significand & 0x7Fu));
    }
    // a denormal result is exact: its mantissa field is product * 2^(d_field - 1), below 0x80
    return (uint16_t)(sign | (product << (d_field - 1)));
}

/// @brief a Q8_0 weight of model.q4nx ([rows / 32][K / 256] blocks) as row-major (rows, K) bf16: bf16(q * d), the values the
///        converter's quantizer was checked against (fake_quant "d5"; it keeps -0 where int8 has only 0). Feeds the
///        prefill's bfp16 packing.
inline buffer<u8> dequant_q80_to_bf16(const buffer<u8>& src, int K){
    const size_t block = q80_block_bytes();
    const int blocks_per_row = K / QXNX_COL_BLOCK_SIZE;
    const size_t row_block_bytes = block * blocks_per_row;
    if (K % QXNX_COL_BLOCK_SIZE != 0 || src.size() % row_block_bytes != 0) {
        throw std::runtime_error("sne_q80::dequant_q80_to_bf16: " + std::to_string(src.size()) + " B is not whole Q8_0 row blocks of K = " +
                                 std::to_string(K));
    }
    const int row_blocks = (int)(src.size() / row_block_bytes);
    constexpr int groups = QXNX_COL_BLOCK_SIZE / GGML_GROUP_SIZE;
    buffer<u8> out((size_t)row_blocks * QXNX_ROW_BLOCK_SIZE * K * sizeof(bf16));
    uint16_t* dst = reinterpret_cast<uint16_t*>(out.data());
    #pragma omp parallel for schedule(static)
    for (int rb = 0; rb < row_blocks; rb++) {
        for (int cb = 0; cb < blocks_per_row; cb++) {
            const u8* blk = src.data() + (size_t)rb * row_block_bytes + (size_t)cb * block;
            const uint16_t* scales = reinterpret_cast<const uint16_t*>(blk);
            const int8_t* qs = reinterpret_cast<const int8_t*>(blk + groups * QXNX_ROW_BLOCK_SIZE * sizeof(bf16));
            for (int r = 0; r < QXNX_ROW_BLOCK_SIZE; r++) {
                uint16_t* row = dst + ((size_t)rb * QXNX_ROW_BLOCK_SIZE + r) * K + (size_t)cb * QXNX_COL_BLOCK_SIZE;
                for (int c = 0; c < QXNX_COL_BLOCK_SIZE; c++) {
                    const uint16_t d = scales[(c / GGML_GROUP_SIZE) * QXNX_ROW_BLOCK_SIZE + r];
                    row[c] = q80_value_bf16(qs[c * QXNX_ROW_BLOCK_SIZE + r], d);
                }
            }
        }
    }
    return out;
}

}  // namespace sne_q80

namespace sne_npu {

/// flush elements [off, off + n) of a BO before the NPU reads them
template <typename T>
inline void sync_to_device_range(buffer<T>& b, size_t off, size_t n) {
    if (n == 0) return;
#if defined(FLM_USE_HRX)
    b.sync_range_to_device_exact(off * sizeof(T), n * sizeof(T));
#else
    b.bo().sync(XCL_BO_SYNC_BO_TO_DEVICE, n * sizeof(T), off * sizeof(T));
#endif
}

/// invalidate elements [off, off + n) of a BO before the host reads them
template <typename T>
inline void sync_from_device_range(buffer<T>& b, size_t off, size_t n) {
    if (n == 0) return;
#if defined(FLM_USE_HRX)
    b.sync_range_from_device_exact(off * sizeof(T), n * sizeof(T));
#else
    b.bo().sync(XCL_BO_SYNC_BO_FROM_DEVICE, n * sizeof(T), off * sizeof(T));
#endif
}

}  // namespace sne_npu

/// The four prefill projections of one layer on mm_bfp16.xclbin: packed weights per layer, packed X scratch, cached call apps.
struct sweep_next_edit_mm_bfp16 {
    /// up|gate is cut into ug_parts calls along N (the kernel's Y pitch is at most 8192)
    enum proj_t { QKV = 0, O, DOWN, UG0, PROJ_COUNT = UG0 + 4 };
    enum xslot_t { X_IN = 0, X_ATT, X_MLP, X_HID, XSLOT_COUNT };
    struct proj_info { uint32_t N = 0, K = 0; size_t w_off = 0; xslot_t slot = X_IN; const char* name = ""; };

    static constexpr uint32_t SLAB = 512;
    static constexpr uint32_t MAX_LDY = 8192;
    uint32_t ug_parts = 0;

    proj_info proj[PROJ_COUNT];
    size_t layer_bytes = 0;
    npu_app_manager* mgr = nullptr;
    npu_xclbin_manager* npu = nullptr;
    buffer<u8> xb[XSLOT_COUNT];
    size_t xb_rows[XSLOT_COUNT] = {0, 0, 0, 0};
    int proj_count = 0;
    std::map<std::tuple<int, uint32_t, uint32_t>, std::unique_ptr<npu_app>> apps;

    using run_t = decltype(std::declval<npu_app&>().create_run(std::declval<buffer<bf16>&>(), std::declval<buffer<u8>&>(), std::declval<buffer<u8>&>()));
    struct pending_t {
        std::vector<run_t> runs;
        int p = -1;
    };

    static uint32_t round_up(uint32_t v, uint32_t m) { return (v + m - 1) / m * m; }
    static uint32_t rounds_of(int rows) { return (uint32_t)((rows + 255) / 256); }

    /// N is padded up to the kernel's 1024-row blocks; ldy (the Y row pitch) is the padded N
    void init(npu_xclbin_manager* npu_, npu_app_manager* mgr_, uint32_t D, uint32_t DQ, uint32_t DK, uint32_t DV, uint32_t I) {
        npu = npu_;
        mgr = mgr_;
        size_t off = 0;
        auto set = [&](proj_t p, uint32_t N, uint32_t K, xslot_t s, const char* name) {
            const uint32_t Np = round_up(N, sne_mm::BLOCK_COLS);
            if (K % 128 || (K / 128 > sne_mm::KC_SINGLE && K % 512)) {
                throw std::runtime_error(std::string("sweep_next_edit_npu: bfp16 mm cannot take ") + name + " (" + std::to_string(N) + " x " + std::to_string(K) + ")");
            }
            proj[p] = {Np, K, off, s, name};
            off += sne_mm::w_bytes(Np, K);
        };
        set(QKV, DQ + DK + DV, D, X_IN, "qkv");
        set(O, D, DQ, X_ATT, "o");
        set(DOWN, D, I, X_HID, "down");
        ug_parts = (2 * I + MAX_LDY - 1) / MAX_LDY;
        const uint32_t part_n = 2 * I / ug_parts;
        if (ug_parts > 4 || 2 * I % ug_parts || part_n % sne_mm::BLOCK_COLS || part_n % (2 * SLAB)) {
            throw std::runtime_error("sweep_next_edit_npu: cannot split up|gate (intermediate_size " + std::to_string(I) + ") into kernel calls");
        }
        static const char* ug_names[4] = {"upgate0", "upgate1", "upgate2", "upgate3"};
        for (uint32_t u = 0; u < ug_parts; u++) set((proj_t)(UG0 + u), part_n, D, X_MLP, ug_names[u]);
        proj_count = UG0 + (int)ug_parts;
        layer_bytes = off;
    }

    /// W rows [N][K] bf16 of one projection into its slot of dst, rows past `rows` zero
    void _pack(u8* dst, proj_t p, const uint16_t* w, uint32_t rows) {
        const proj_info& pi = proj[p];
        std::vector<uint16_t> padded;
        const uint16_t* src = w;
        if (rows < pi.N) {
            padded.assign((size_t)pi.N * pi.K, 0);
            std::memcpy(padded.data(), w, (size_t)rows * pi.K * sizeof(uint16_t));
            src = padded.data();
        }
        sne_mm::pack_w(dst + pi.w_off, src, pi.N, pi.K);
    }

    /// one layer's packed weights from the Q8_0 tensors of model.q4nx
    template <typename layer_def_t>
    void pack_layer(layer_def_t& wd, int layer_idx, Q4NX& q4nx, buffer<u8>& dst) {
        auto load_rows = [&](weight_desc_t& d) {
            buffer<u8> raw;
            q4nx.load_weights(raw, d.format_name(layer_idx));
            const uint32_t K = d.shape[0];
            buffer<u8> rows = sne_q80::dequant_q80_to_bf16(raw, (int)K);
            const uint32_t N = d.shape[1];
            std::vector<uint16_t> out((size_t)N * K);
            std::memcpy(out.data(), rows.data(), out.size() * sizeof(uint16_t));
            return out;
        };
        auto append = [](std::vector<uint16_t>& dst_rows, const std::vector<uint16_t>& src_rows) {
            dst_rows.insert(dst_rows.end(), src_rows.begin(), src_rows.end());
        };
        u8* base = dst.data();
        {
            std::vector<uint16_t> qkv = load_rows(wd.attn_q);
            append(qkv, load_rows(wd.attn_k));
            append(qkv, load_rows(wd.attn_v));
            const uint32_t rows = wd.attn_q.shape[1] + wd.attn_k.shape[1] + wd.attn_v.shape[1];
            _pack(base, QKV, qkv.data(), rows);
        }
        _pack(base, O, load_rows(wd.attn_output).data(), wd.attn_output.shape[1]);
        {
            const uint32_t I = wd.ffn_up.shape[1];
            const uint32_t K = wd.ffn_up.shape[0];
            std::vector<uint16_t> up = load_rows(wd.ffn_up);
            std::vector<uint16_t> gate = load_rows(wd.ffn_gate);
            std::vector<uint16_t> ug((size_t)2 * I * K);
            const size_t slab_elems = (size_t)SLAB * K;
            for (uint32_t s = 0; s < I / SLAB; s++) {
                std::memcpy(ug.data() + (2 * s) * slab_elems, up.data() + s * slab_elems, slab_elems * sizeof(uint16_t));
                std::memcpy(ug.data() + (2 * s + 1) * slab_elems, gate.data() + s * slab_elems, slab_elems * sizeof(uint16_t));
            }
            const uint32_t part_n = proj[UG0].N;
            for (uint32_t u = 0; u < ug_parts; u++) {
                _pack(base, (proj_t)(UG0 + u), ug.data() + (size_t)u * part_n * K, part_n);
            }
        }
        _pack(base, DOWN, load_rows(wd.ffn_down).data(), wd.ffn_down.shape[1]);
        dst.sync_to_device();
    }

    /// sizes every X slot for an L-row prefill; call with no run in flight
    void reserve_x(int L) {
        const size_t end = (size_t)rounds_of(L) * 256;
        for (int s = 0; s < XSLOT_COUNT; s++) {
            uint32_t K = 0;
            for (int p = 0; p < proj_count; p++) {
                if (proj[p].slot == s) K = std::max(K, proj[p].K);
            }
            if (K == 0 || xb_rows[s] >= end) continue;
            const size_t rows = (end + 511) / 512 * 512;
            xb[s] = npu->create_bo_buffer<u8>(sne_mm::x_bytes((uint32_t)rows, K));
            xb_rows[s] = rows;
        }
    }

    /// rows [r0, r0 + n) into slot s, rows up to the next 256 boundary zero; r0 % 256 == 0. row16(r, k, scratch) returns
    /// a pointer to the 16 bf16 values of row r, columns k .. k + 15 (its own data, or scratch filled in place).
    template <typename F>
    void pack_x_with(xslot_t s, int r0, int n, uint32_t K, F&& row16) {
        const uint32_t KC = K / 128;
        const int end = (int)rounds_of(r0 + n) * 256;
        if (r0 % 256 != 0 || xb_rows[s] < (size_t)end) throw std::runtime_error("sweep_next_edit_npu: bad X slot rows, reserve_x() first");
        uint8_t* dst = xb[s].data();
        const int b0 = r0 / 16;
        const int blocks = (end - r0) / 16;
        #pragma omp parallel for num_threads(sne_host_threads()) schedule(static)
        for (int b = b0; b < b0 + blocks; b++) {
            alignas(64) uint16_t scratch[16];
            for (int i = 0; i < 16; i++) {
                const int r = 16 * b + i;
                if (r < r0 + n) {
                    for (uint32_t k8 = 0; k8 < K / 8; k8 += 2) {
                        const uint16_t* v = row16(r, 8 * k8, scratch);
                        sne_mm::encode2(dst + sne_mm::x_block_offset(r, k8, KC), dst + sne_mm::x_block_offset(r, k8 + 1, KC), v);
                    }
                } else {
                    for (uint32_t k8 = 0; k8 < K / 8; k8++) std::memset(dst + sne_mm::x_block_offset(r, k8, KC), 0, 9);
                }
            }
        }
        const size_t row_bytes = sne_mm::x_bytes(16, K) / 16;
        sne_npu::sync_to_device_range(xb[s], (size_t)r0 * row_bytes, (size_t)(end - r0) * row_bytes);
    }

    /// rows [r0, r0 + n) of src (bf16, row pitch ld, row 0 = slot row 0) into slot s
    void pack_x(xslot_t s, const bf16* src, size_t ld, int r0, int n, uint32_t K) {
        const uint16_t* base = reinterpret_cast<const uint16_t*>(src);
        pack_x_with(s, r0, n, K, [base, ld](int r, uint32_t k, uint16_t*) { return base + (size_t)r * ld + k; });
    }

    npu_app& app_for(int p, uint32_t R, uint32_t round0) {
        const auto key = std::make_tuple(p, R, round0);
        auto it = apps.find(key);
        if (it != apps.end()) return *it->second;
        const proj_info& pi = proj[p];
        const uint32_t KC = pi.K / 128;
        sne_mm::call_t c{R, KC, pi.N / sne_mm::BLOCK_COLS, pi.N, 0};
        c.x_words = (size_t)round0 * 256 / 16 * KC * sne_mm::X_BLOCK_WORDS;
        c.w_words = pi.w_off / 4;
        c.y_elems = (size_t)round0 * 256 * pi.N;
        auto app = std::make_unique<npu_app>(mgr->create_app());
        sne_mm::gen_gemm(app->seq(), c);
        return *apps.emplace(key, std::move(app)).first->second;
    }

    /// Y rows [r0, r0 + n) (pitch proj[p].N) = X slot rows [r0, r0 + n) times projection p of the layer weights w;
    /// started, not waited for. r0 % 256 == 0.
    pending_t start(proj_t p, buffer<u8>& w, buffer<bf16>& y, int r0, int n) {
        const proj_info& pi = proj[p];
        const uint32_t KC = pi.K / 128;
        const bool stream = KC > sne_mm::KC_SINGLE;
        const uint32_t cap = stream ? std::min(sne_mm::MAX_ROUNDS, sne_mm::MAX_QUEUE_REPEAT / KC) : sne_mm::MAX_ROUNDS;
        const uint32_t first = (uint32_t)r0 / 256;
        const uint32_t total = rounds_of(r0 + n) - first;
        const uint32_t calls = (total + cap - 1) / cap;
        pending_t pend;
        pend.p = p;
        uint32_t done = 0;
        for (uint32_t c = 0; c < calls; c++) {
            const uint32_t R = (total - done + (calls - c) - 1) / (calls - c);
            pend.runs.emplace_back(app_for(p, R, first + done).create_run(y, xb[pi.slot], w));
            pend.runs.back().start();
            done += R;
        }
        return pend;
    }

    void wait(pending_t& pend) {
        for (auto& r : pend.runs) flm::npu::wait_for_completion(r, std::string("sweep-next-edit bfp16 mm ") + proj[pend.p].name);
        pend.runs.clear();
    }

    void run(proj_t p, buffer<u8>& w, buffer<bf16>& y, int r0, int n) {
        pending_t pend = start(p, w, y, r0, n);
        wait(pend);
    }
};

#endif
