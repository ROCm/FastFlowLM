// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#pragma once
/// \file d1_acc16.hpp
/// \brief host side of the d1 prompt matmul (FLM_Xclbin/dequant_mm_bfp16_acc16_512x1024, MODEL_TYPE TEXT_W16; the
///        engine's copy of its host/seq_gen.hpp, keep in sync): bf16 weights packed once at load into bfp16 tiles,
///        the x operand in bfp16 from DDR, bf16 partial sums between 256-k slices.
///          arg 0: y  bf16 [rows][pitch] (or, act 5, the hidden channels as the next mm's x: hid_bytes)
///          arg 1: x  bfp16 [rows / 8][Din / 8] tiles of 72 B (8 rows x 8 k: per row one exponent byte + 8 int8),
///                    see pack_group, or an act 5 output (x_hid)
///          arg 2: w  pack_w16's layout
///        A round is 512 rows x 1024 output columns: core (row r, column c) computes rows 128 r .. of the round x
///        columns 128 c .., memtile j returns rows 128 (j % 4) .. x columns 512 (j / 4) ..
#include <cassert>
#include <cstdint>
#include <cstring>
#include <immintrin.h>
#include <omp.h>
#include "typedef.hpp"
#include "npu_utils/npu_instr_utils.hpp"

namespace d1_acc16 {

// RTP addresses (build/TEXT_W16/xclbins/rtp_addresses.txt of the unit; the same on every core row)
static constexpr uint32_t K_DIV_K_ADDR = 5376;   // Din / 256
static constexpr uint32_t ACT_ADDR     = 5440;   // 0 none, 1 silu, 2 tanh GELU (bf16), 3 GLU, 5 GLU -> bfp16 x

static constexpr uint32_t ROUND_M = 512, ROUND_N = 1024, K_SLICE = 256;
static constexpr uint32_t TILE_BYTES = 72;

inline size_t x_bytes(size_t rows, uint32_t Din) { return rows * Din / 8 * 9; }

/// 16 consecutive fp32 values -> two bfp16 blocks (9 B each) at d0 and d1 (zero stack spills, direct XMM extract).
inline void pack16_f32(__m512 vf, uint8_t* d0, uint8_t* d1) {
    const __m512i e_min = _mm512_set1_epi32(6), e_mask = _mm512_set1_epi32(0xFF), bias = _mm512_set1_epi32(260);
    const __m512i u = _mm512_castps_si512(vf);
    __m512i e = _mm512_and_si512(_mm512_srli_epi32(u, 23), e_mask);
    e = _mm512_max_epu32(e, _mm512_shuffle_epi32(e, _MM_PERM_CDAB));
    e = _mm512_max_epu32(e, _mm512_shuffle_epi32(e, _MM_PERM_BADC));
    e = _mm512_max_epu32(e, _mm512_shuffle_i32x4(e, e, _MM_SHUFFLE(2, 3, 0, 1)));
    const __mmask16 live = _mm512_cmpge_epu32_mask(e, e_min);
    const __m512 scale = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_sub_epi32(bias, e), 23));
    const __m512i q = _mm512_cvt_roundps_epi32(_mm512_mul_ps(vf, scale),
                                               _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m128i mv = _mm512_maskz_cvtsepi32_epi8(live, q);
    const __m512i em = _mm512_maskz_mov_epi32(live, e);
    d0[0] = (uint8_t)_mm_cvtsi128_si32(_mm512_castsi512_si128(em));
    const uint64_t m0 = (uint64_t)_mm_cvtsi128_si64(mv);
    std::memcpy(d0 + 1, &m0, 8);
    d1[0] = (uint8_t)_mm_cvtsi128_si32(_mm512_extracti32x4_epi32(em, 2));
    const uint64_t m1 = (uint64_t)_mm_extract_epi64(mv, 1);
    std::memcpy(d1 + 1, &m1, 8);
}

/// 16 consecutive bf16 values -> two bfp16 blocks (9 B each) at d0 and d1.
/// Bit-exact with the unit's acc16::pack_block.
inline void pack16(const uint16_t* src, uint8_t* d0, uint8_t* d1) {
    const __m512i u = _mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)src)), 16);
    pack16_f32(_mm512_castsi512_ps(u), d0, d1);
}

/// 8 rows of x (bf16 bits, row r at x + r * stride) -> their x_bytes(8, Din) bytes of the x operand (Din % 16 == 0).
/// K-tiled outer loop writes 144 contiguous bytes per (kt, kt+1) tile pair instead of striding across all tiles.
inline void pack_group(uint8_t* dst, const uint16_t* x, size_t stride, uint32_t Din) {
    const uint32_t kt_n = Din / 8;
    for (uint32_t kt = 0; kt < kt_n; kt += 2) {
        uint8_t* tile0 = dst + (size_t)kt * TILE_BYTES;
        const size_t k_off = (size_t)kt * 8;
        for (uint32_t r = 0; r < 8; r++) {
            uint8_t* d0 = tile0 + (size_t)r * 9;
            pack16(x + (size_t)r * stride + k_off, d0, d0 + TILE_BYTES);
        }
    }
}

// GLU into bfp16 x (act 5): the hidden channels leave as the x operand of the next mm (x_hid), in regions of
// 128 KB, one per 128 rows and 256 channel k slice
static constexpr uint32_t HID_REGION_BYTES = 128 * 1024;
inline size_t hid_bytes(size_t rows, uint32_t channels) { return rows / 128 * (channels / K_SLICE) * HID_REGION_BYTES; }

// Per 128 output columns p and 256 k slice s, two k halves of W16_HALF_BYTES: the 4 half regions of the cores' w
// (block b = columns 128 p + 32 b ..: [kt 16][n8 4] tiles of 8 weight rows x 8 k, one bfp16 block per row) followed
// by the 128 bf16 biases of the columns (zero here).
static constexpr uint32_t W16_HALF_BYTES = 4 * 16 * 4 * TILE_BYTES + 128 * 2;   // 18688
inline size_t w16_bytes(uint32_t Din, uint32_t Dout) { return (size_t)Dout / 128 * (Din / K_SLICE) * 2 * W16_HALF_BYTES; }

/// w(row, k): pointer to the 16 consecutive bf16 weights (row, k ..) (k a multiple of 16) -> dst of
/// w16_bytes(Din, Dout), with the bf16 biases [Dout] (nullptr: zero; the kernel starts every output from its bias).
/// Bit-exact with the unit's acc16_pack_w16.
template <typename W>
inline void pack_w16(uint8_t* dst, W&& w, uint32_t Din, uint32_t Dout, const uint16_t* bias = nullptr) {
    assert(Din % K_SLICE == 0 && Dout % 128 == 0);
    const uint32_t slices = Din / K_SLICE;
    // one flat loop over (p, s) with a signed index: MSVC's /openmp is OpenMP 2.0 (no collapse, C3016)
    const int ps_count = (int)(Dout / 128 * slices);
    #pragma omp parallel for schedule(static)
    for (int ps = 0; ps < ps_count; ps++) {
        const uint32_t p = (uint32_t)ps / slices, s = (uint32_t)ps % slices;
        for (uint32_t kh = 0; kh < 2; kh++) {
            uint8_t* h = dst + (((size_t)p * slices + s) * 2 + kh) * W16_HALF_BYTES;
            for (uint32_t b = 0; b < 4; b++)
                for (uint32_t kt = 0; kt < 16; kt += 2)
                    for (uint32_t j = 0; j < 4; j++)
                        for (uint32_t r = 0; r < 8; r++) {
                            uint8_t* d = h + ((b * 16 + kt) * 4 + j) * TILE_BYTES + r * 9;
                            pack16(w(128 * p + 32 * b + 8 * j + r, K_SLICE * s + 128 * kh + 8 * kt), d, d + 4 * TILE_BYTES);
                        }
            uint8_t* bh = h + 4 * 16 * 4 * TILE_BYTES;
            if (bias) memcpy(bh, bias + 128 * p, 128 * sizeof(bf16));
            else memset(bh, 0, 128 * sizeof(bf16));
        }
    }
}

/// GLU weights (act 5): packed row r of the [up 512 | gate 512] slabs the kernel expects, as the unit's
/// acc16_pack_w16_glu reorders them: 128-row group 8 s + c holds up channels 512 s + 64 c .. then gate channels
/// 512 s + 64 c .. (the 64 hidden channels of core column c of slab s). Returns (is_gate, channel).
inline std::pair<bool, uint32_t> glu_row(uint32_t r) {
    const uint32_t g = r / 128, s = g / 8, c = g % 8, i = r % 128;
    return {i >= 64, 512 * s + 64 * c + i % 64};
}

/// rows a multiple of 512, Din of 256, Dout (weight rows) of 1024, or of 512 and >= 1536 when not GLU; offsets in
/// bytes (w, x) / elements (y); y_pitch = y row pitch in elements (0: Dout)
///   act 0 none: y[:, n] = x . w[n] (+ the packed bias); act 2: tanh GELU of that, in bf16
///   act 5 GLU, y = the Dout / 2 hidden channels silu(gate) * up as bfp16 x in hid_bytes(rows, Dout / 2)
///   x_hid: x is such an act 5 output with Din channels (at x_offset)
inline void gen_mm(npu_sequence* seq, const uint32_t rows, const uint32_t Din, const uint32_t Dout,
                   const size_t w_offset, const size_t y_offset, const int act, const size_t x_offset = 0,
                   uint32_t y_pitch = 0, const bool x_hid = false) {
    static constexpr npu_tiles IT[8] = {IT0, IT1, IT2, IT3, IT4, IT5, IT6, IT7};
    const bool glu = act == 3 || act == 5, half = Dout % ROUND_N == 512;
    assert(rows % ROUND_M == 0 && Din % K_SLICE == 0 && (act == 0 || act == 1 || act == 2 || act == 5));
    assert(Dout % ROUND_N == 0 || (half && !glu && Dout >= 3 * 512));
    assert(!x_hid || Din / K_SLICE <= 64);   // the slices are the x BD's repeat count
    if (y_pitch == 0) y_pitch = Dout;
    assert(y_pitch >= Dout && y_pitch % 2 == 0);
    assert(w_offset % 4 == 0 && x_offset % 4 == 0 && y_offset % 2 == 0);
    const uint32_t slices = Din / K_SLICE;
    const uint32_t slice_words = 2 * W16_HALF_BYTES / 4;   // 9344 = 16 x 584
    const uint32_t x_row8_words = Din / 8 * TILE_BYTES / 4;

    seq->clear_cmds();
    for (int row = 2; row < 6; row++)
        for (uint32_t col = 0; col < 8; col++) {
            seq->rtp_write(get_tile(row, col), K_DIV_K_ADDR, slices);
            seq->rtp_write(get_tile(row, col), ACT_ADDR, act);
        }

    // one round: per column c the weights of core column c (the 128-row group of pair `pair(c)`) and the y of
    // memtile c (rows 128 (c % 4) .., 512 columns from `col(c)`)
    uint32_t round = 0;
    auto emit = [&](uint32_t rm, auto pair, auto col) {
        const uint32_t bd_offset = (round % 2) * 8;
        const npu_bd_id y_bd = npu_bd_id(0 + bd_offset), x_bd = npu_bd_id(1 + bd_offset), w_bd = npu_bd_id(2 + bd_offset);
        for (uint32_t c = 0; c < 8; c++) {
            const uint32_t p = pair(c), group = glu ? 8 * (p / 16) + p % 16 : p / 2;
            const uint32_t w_word = (uint32_t)(w_offset / 4) + group * slices * slice_words;
            seq->npu_dma_memcpy_nd(4, 2, MM2S, IT[c], w_bd, it_channel_1,
                {0, 0, 0, w_word}, {1, slices, 16, slice_words / 16}, {0, slice_words, slice_words / 16, 1},
                -1, 0, false, aggressive_cache);
            if (act == 5) {
                // the region of rows 128 (4 rm + c % 4) .., channel slice col(c) / 512: per row the 4 cores'
                // 256 B to their 32 KB quarters
                const uint32_t region = (4 * rm + c % 4) * (Dout / 512) + col(c) / 512;
                const uint32_t y_word = (uint32_t)(y_offset / 2) + region * (HID_REGION_BYTES / 4);
                seq->npu_dma_memcpy_nd(4, 0, S2MM, IT[c], y_bd, it_channel_0,
                    {0, 0, 0, y_word}, {1, 128, 4, 64}, {0, 64, 8192, 1}, -1, 0, true);
            } else {
                const uint32_t y_elem = (uint32_t)y_offset + (ROUND_M * rm + 128 * (c % 4)) * y_pitch + col(c);
                seq->npu_dma_memcpy_nd(2, 0, S2MM, IT[c], y_bd, it_channel_0,
                    {0, 0, 0, y_elem}, {1, 1, 128, 512}, {0, 0, y_pitch, 1}, -1, 0, true);
            }
        }
        for (uint32_t i = 0; i < 4; i++) {
            // core row i: 16 row groups of 8 x [k slice][group][32 tiles]
            if (x_hid) {
                // per k slice the region of the core row's 128 rows: per group the 4 quarters' 8 tiles
                const uint32_t x_word = (uint32_t)(x_offset / 4) + (4 * rm + i) * slices * (HID_REGION_BYTES / 4);
                seq->npu_dma_memcpy_nd(4, 1, MM2S, IT[2 * i], x_bd, it_channel_0,
                    {0, 0, 0, x_word}, {slices, 16, 4, 8 * TILE_BYTES / 4}, {HID_REGION_BYTES / 4, 512, 8192, 1});
            } else {
                const uint32_t x_word = (uint32_t)(x_offset / 4) + (64 * rm + 16 * i) * x_row8_words;
                seq->npu_dma_memcpy_nd(4, 1, MM2S, IT[2 * i], x_bd, it_channel_0,
                    {0, 0, 0, x_word}, {1, slices, 16, 32 * TILE_BYTES / 4}, {0, 32 * TILE_BYTES / 4, x_row8_words, 1});
            }
        }
        // the previous round's output is complete before its BD ids come round again
        if (round > 0)
            for (uint32_t c = 0; c < 8; c++) seq->npu_dma_wait(IT[c], S2MM, it_channel_0);
        round++;
    };

    const uint32_t rounds_m = rows / ROUND_M, rounds_n = Dout / ROUND_N;
    const uint32_t col0 = half ? 512 : 0, pair0 = half ? 8 : 0;
    for (uint32_t rm = 0; rm < rounds_m; rm++) {
        if (half)
            emit(rm, [](uint32_t c) { return 2 * (c % 4); }, [](uint32_t c) { return c < 4 ? 0u : 1024u; });
        for (uint32_t rn = 0; rn < rounds_n; rn++) {
            if (glu)
                emit(rm, [&](uint32_t c) { return 16 * rn + c; }, [&](uint32_t c) { return ROUND_N * rn + 512 * (c / 4); });
            else
                emit(rm, [&](uint32_t c) { return pair0 + 16 * rn + 2 * c; },
                     [&](uint32_t c) { return col0 + ROUND_N * rn + 512 * (c / 4); });
        }
    }
    for (uint32_t c = 0; c < 8; c++) seq->npu_dma_wait(IT[c], S2MM, it_channel_0);
    seq->cmds2seq();
}

// ---- SHARE_W16 / SHARE_W16_GLU (512x1024 Layout E + postpipeliner + 2x4608 B overlapped w DMA + compact act==5/7) ----
static constexpr uint32_t HID_REGION_BYTES_S = 72 * 1024;
static constexpr uint32_t HID_SCRATCH_WORDS_S = 23552;
static constexpr uint32_t W16_SHARE_HALF_BYTES = 4 * 16 * 4 * TILE_BYTES;   // 18432 (W_E or W_O per column per k-slice)
static constexpr uint32_t W16_SHARE_SLICE_BYTES = 2 * W16_SHARE_HALF_BYTES; // 36864 (9216 uint32 words = 18 * 512)

inline size_t hid_bytes_s(size_t rows, uint32_t channels) {
    return (rows / 256) * (channels / K_SLICE) * HID_REGION_BYTES_S + (size_t)HID_SCRATCH_WORDS_S * 4;
}

inline size_t w16_share_bytes(uint32_t Din, uint32_t Dout) {
    return (size_t)(Dout / 128) * (Din / K_SLICE) * W16_SHARE_SLICE_BYTES;
}

/// Pack BF16 weights [Dout][Din] directly into SHARE_W16 tiles: per 128-col group p and 256-k slice s,
/// W_E (18432 B, kh order [0, 1]) then W_O (18432 B, kh order [1, 0]), each [nh 4][kh_i 2][kt 16][n2 2][72 B].
/// For GLU (`is_glu = true`), w(r, k) is called with `glu_row`-ordered rows (b=0: up 0..31, b=1: up 32..63,
/// b=2: gate 0..31, b=3: gate 32..63), so W_E gets blocks (0, 2) and W_O gets blocks (1, 3).
template <typename W>
inline void pack_w16_share(uint8_t* dst, W&& w, uint32_t Din, uint32_t Dout, bool is_glu = false) {
    assert(Din % K_SLICE == 0 && Dout % 128 == 0);
    const uint32_t slices = Din / K_SLICE;
    const int ps_count = (int)((Dout / 128) * slices);
    #pragma omp parallel for schedule(static)
    for (int ps = 0; ps < ps_count; ps++) {
        const uint32_t p = (uint32_t)ps / slices, s = (uint32_t)ps % slices;
        uint8_t* base = dst + ((size_t)p * slices + s) * W16_SHARE_SLICE_BYTES;
        for (uint32_t wo = 0; wo < 2; wo++) {
            uint8_t* h = base + wo * W16_SHARE_HALF_BYTES;
            for (uint32_t nh = 0; nh < 4; nh++) {
                const uint32_t b = is_glu ? ((nh < 2 ? 0u : 2u) + wo) : (2u * wo + (nh / 2));
                const uint32_t sub = nh & 1;
                uint8_t* nh_dst = h + nh * (2 * 16 * 2 * TILE_BYTES);
                for (uint32_t kh_i = 0; kh_i < 2; kh_i++) {
                    const uint32_t kh = wo ? (1u - kh_i) : kh_i;
                    for (uint32_t kt = 0; kt < 16; kt += 2) {
                        for (uint32_t n2 = 0; n2 < 2; n2++) {
                            const uint32_t j = 2 * sub + n2;
                            for (uint32_t r = 0; r < 8; r++) {
                                uint8_t* d0 = nh_dst + ((kh_i * 16 + kt) * 2 + n2) * TILE_BYTES + r * 9;
                                uint8_t* d1 = nh_dst + ((kh_i * 16 + kt + 1) * 2 + n2) * TILE_BYTES + r * 9;
                                pack16(w(128 * p + 32 * b + 8 * j + r, K_SLICE * s + 128 * kh + 8 * kt), d0, d1);
                            }
                        }
                    }
                }
            }
        }
    }
}

/// Repack pre-packed TEXT_W16 tiles (`.w16` on disk, e.g. d1:2b) into SHARE_W16 tiles in RAM (bit-exact tile copy).
inline void repack_w16_to_share(uint8_t* dst, const uint8_t* src, uint32_t Din, uint32_t Dout, bool is_glu = false) {
    assert(Din % K_SLICE == 0 && Dout % 128 == 0);
    const uint32_t slices = Din / K_SLICE;
    const int ps_count = (int)((Dout / 128) * slices);
    #pragma omp parallel for schedule(static)
    for (int ps = 0; ps < ps_count; ps++) {
        const uint32_t p = (uint32_t)ps / slices, s = (uint32_t)ps % slices;
        const uint8_t* src_kh0 = src + (((size_t)p * slices + s) * 2 + 0) * W16_HALF_BYTES;
        const uint8_t* src_kh1 = src + (((size_t)p * slices + s) * 2 + 1) * W16_HALF_BYTES;
        uint8_t* base = dst + ((size_t)p * slices + s) * W16_SHARE_SLICE_BYTES;
        for (uint32_t wo = 0; wo < 2; wo++) {
            uint8_t* h = base + wo * W16_SHARE_HALF_BYTES;
            for (uint32_t nh = 0; nh < 4; nh++) {
                const uint32_t b = is_glu ? ((nh < 2 ? 0u : 2u) + wo) : (2u * wo + (nh / 2));
                const uint32_t sub = nh & 1;
                uint8_t* nh_dst = h + nh * (2 * 16 * 2 * TILE_BYTES);
                for (uint32_t kh_i = 0; kh_i < 2; kh_i++) {
                    const uint8_t* sh = (wo ? (1u - kh_i) : kh_i) ? src_kh1 : src_kh0;
                    for (uint32_t kt = 0; kt < 16; kt++) {
                        const uint8_t* st = sh + ((b * 16 + kt) * 4 + 2 * sub) * TILE_BYTES;
                        uint8_t* dt = nh_dst + (kh_i * 16 + kt) * 2 * TILE_BYTES;
                        std::memcpy(dt, st, 2 * TILE_BYTES);
                    }
                }
            }
        }
    }
}

/// Generate NPU instruction sequence for SHARE_W16 / SHARE_W16_GLU (rows % 512 == 0, Din % 256 == 0, Dout % 1024 == 0).
/// `w_m4`: MemTile-resident W mode (Din == 2048, rows % 2048 == 0): loads 288 KB W once per 4 M-rounds (4x less DDR W).
inline void gen_mm_share(npu_sequence* seq, uint32_t rows, uint32_t Din, uint32_t Dout,
                         size_t w_offset, size_t y_offset, int act, size_t x_offset = 0,
                         uint32_t y_pitch = 0, bool x_hid = false, size_t scratch_byte_off = 0,
                         bool rn_outer = true, bool w_m4 = false) {
    static constexpr npu_tiles IT[8] = {IT0, IT1, IT2, IT3, IT4, IT5, IT6, IT7};
    const bool compact_glu = act == 5 || act == 7;
    assert(rows % ROUND_M == 0 && Din % K_SLICE == 0 && Dout % ROUND_N == 0);
    assert(act == 0 || act == 1 || act == 2 || act == 5 || act == 7);
    assert(!x_hid || Din / K_SLICE <= 64);
    assert(!w_m4 || (Din == 2048 && rows % 2048 == 0 && rn_outer));
    if (y_pitch == 0) y_pitch = Dout;
    assert(w_offset % 4 == 0 && x_offset % 4 == 0 && y_offset % 2 == 0);

    const uint32_t slices = Din / K_SLICE;
    const uint32_t slice_words = W16_SHARE_SLICE_BYTES / 4;   // 9216 = 18 * 512
    const uint32_t x_row8_words = Din / 8 * TILE_BYTES / 4;
    const uint32_t rounds_m = rows / ROUND_M, rounds_n = Dout / ROUND_N;

    seq->clear_cmds();
    for (int row = 2; row < 6; row++)
        for (uint32_t col = 0; col < 8; col++) {
            seq->rtp_write(get_tile(row, col), K_DIV_K_ADDR, slices);
            seq->rtp_write(get_tile(row, col), ACT_ADDR, act);
        }

    uint32_t round = 0;
    auto emit = [&](uint32_t rm, uint32_t rn) {
        const uint32_t bd_offset = (round % 2) * 8;
        const npu_bd_id y_bd = npu_bd_id(0 + bd_offset), x_bd = npu_bd_id(1 + bd_offset),
                        w_bd = npu_bd_id(2 + bd_offset), y2_bd = npu_bd_id(3 + bd_offset);
        for (uint32_t c = 0; c < 8; c++) {
            if (!w_m4 || (rm % 4 == 0)) {
                const uint32_t p = 8 * rn + c;
                const uint32_t w_word = (uint32_t)(w_offset / 4) + p * slices * slice_words;
                seq->npu_dma_memcpy_nd(4, 2, MM2S, IT[c], w_bd, it_channel_1,
                    {0, 0, 0, w_word}, {1, slices, 18, 512}, {0, slice_words, 512, 1},
                    -1, 0, false, aggressive_cache);
            }
            const uint32_t a = c / 2;
            const uint32_t ycol = ROUND_N * rn + 512 * (a / 2) + 256 * (a % 2);
            if (compact_glu) {
                const uint32_t region = (2 * rm + c % 2) * (Dout / 512) + ycol / 512;
                const uint32_t y_word = (uint32_t)(y_offset / 2) + region * (HID_REGION_BYTES_S / 4) + (a % 2) * (HID_REGION_BYTES_S / 8);
                seq->npu_dma_memcpy_nd(4, 0, S2MM, IT[c], y_bd, it_channel_0,
                    {0, 0, 0, y_word}, {1, 72, 4, 32}, {0, 32, HID_REGION_BYTES_S / 32, 1}, -1, 0, true);
                if (act == 5) {
                    const uint32_t s_word = scratch_byte_off
                        ? (uint32_t)(scratch_byte_off / 4)
                        : (uint32_t)(y_offset / 2) + (rows / 256) * (Dout / 512) * (HID_REGION_BYTES_S / 4);
                    seq->npu_dma_memcpy_nd(4, 0, S2MM, IT[c], y2_bd, it_channel_0,
                        {0, 0, 0, s_word}, {1, 1, 1, HID_SCRATCH_WORDS_S}, {0, 0, 0, 1}, -1, 0, true);
                }
            } else {
                const uint32_t y_elem = (uint32_t)y_offset + (ROUND_M * rm + 256 * (c % 2)) * y_pitch + ycol;
                seq->npu_dma_memcpy_nd(2, 0, S2MM, IT[c], y_bd, it_channel_0,
                    {0, 0, 0, y_elem}, {1, 1, 256, 256}, {0, 0, y_pitch, 1}, -1, 0, true);
            }
        }
        for (uint32_t i = 0; i < 4; i++) {
            if (x_hid) {
                const uint32_t x_word = (uint32_t)(x_offset / 4) + (2 * rm + i / 2) * slices * (HID_REGION_BYTES_S / 4) + (i % 2) * (HID_REGION_BYTES_S / 8);
                seq->npu_dma_memcpy_nd(4, 1, MM2S, IT[2 * i], x_bd, it_channel_0,
                    {0, 0, 0, x_word}, {slices, 32, 4, 4 * TILE_BYTES / 4}, {HID_REGION_BYTES_S / 4, 4 * TILE_BYTES / 4, HID_REGION_BYTES_S / 32, 1}, -1, 0, false);
            } else {
                const uint32_t x_word = (uint32_t)(x_offset / 4) + (64 * rm + 32 * (i / 2)) * x_row8_words + (i % 2) * (16 * TILE_BYTES / 4);
                seq->npu_dma_memcpy_nd(4, 1, MM2S, IT[2 * i], x_bd, it_channel_0,
                    {0, 0, 0, x_word}, {1, slices, 32, 16 * TILE_BYTES / 4}, {0, 32 * TILE_BYTES / 4, x_row8_words, 1}, -1, 0, false);
            }
        }
        if (round > 0)
            for (uint32_t c = 0; c < 8; c++) {
                seq->npu_dma_wait(IT[c], S2MM, it_channel_0);
                if (act == 5) seq->npu_dma_wait(IT[c], S2MM, it_channel_0);
            }
        round++;
    };

    if (rn_outer) {
        for (uint32_t rn = 0; rn < rounds_n; rn++)
            for (uint32_t rm = 0; rm < rounds_m; rm++) emit(rm, rn);
    } else {
        for (uint32_t rm = 0; rm < rounds_m; rm++)
            for (uint32_t rn = 0; rn < rounds_n; rn++) emit(rm, rn);
    }
    for (uint32_t c = 0; c < 8; c++) {
        seq->npu_dma_wait(IT[c], S2MM, it_channel_0);
        if (act == 5) seq->npu_dma_wait(IT[c], S2MM, it_channel_0);
    }
    seq->cmds2seq();
}

// ---- In-memory SHARE_Q4_0 packing (5120 B per 32x256 block, pair-interleaved vblocks=2, 0.625 B/weight) ----
static constexpr uint32_t Q4_0_BLOCK_BYTES = 5120;

inline size_t q4_0_bytes(uint32_t Din, uint32_t Dout) {
    return (size_t)(Dout / 64) * (Din / K_SLICE) * 2 * Q4_0_BLOCK_BYTES;
}

inline uint16_t f32_to_bf16_rne(float v) {
    uint32_t u;
    std::memcpy(&u, &v, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

inline float bf16_to_f32_scalar(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float v;
    std::memcpy(&v, &u, 4);
    return v;
}

/// Quantize a 32x256 float tile into one 5120 B signed Q4_0 block (scale[8][32] bf16, min[8][32]=0, qs[2][256][8]).
inline void pack_q4_0_block(uint8_t* blk, const float w[32][256]) {
    uint16_t* sc = reinterpret_cast<uint16_t*>(blk);
    std::memset(blk + 512, 0, 512);   // zero mins
    uint8_t* q0 = blk + 1024;
    uint8_t* q1 = blk + 3072;
    int8_t qv[32][32];
    for (int g = 0; g < 8; g++) {
        const int k0 = g * 32;
        for (int r = 0; r < 32; r++) {
            float m = 0.0f;
            for (int k = 0; k < 32; k++) {
                const float a = std::fabs(w[r][k0 + k]);
                if (a > m) m = a;
            }
            const uint16_t sb = f32_to_bf16_rne(m * (1.0f / 7.0f));
            sc[g * 32 + r] = sb;
            const float sf = bf16_to_f32_scalar(sb);
            const float inv = sf > 0.0f ? (1.0f / sf) : 0.0f;
            for (int k = 0; k < 32; k++) {
                int qi = (int)std::nearbyintf(w[r][k0 + k] * inv);
                if (qi < -8) qi = -8;
                if (qi > 7) qi = 7;
                qv[r][k] = (int8_t)qi;
            }
        }
        for (int k = 0; k < 32; k++) {
            uint8_t* d0 = q0 + (size_t)(k0 + k) * 8;
            uint8_t* d1 = q1 + (size_t)(k0 + k) * 8;
            for (int j = 0; j < 8; j++) {
                d0[j] = (uint8_t)((qv[2 * j][k] & 0xF) | ((qv[2 * j + 1][k] & 0xF) << 4));
                d1[j] = (uint8_t)((qv[16 + 2 * j][k] & 0xF) | ((qv[16 + 2 * j + 1][k] & 0xF) << 4));
            }
        }
    }
}

/// Pack BF16 weights [Dout][Din] into pair-interleaved SHARE_Q4_0 layout in RAM (is_glu: 512-ch [up|gate] slabs).
template <typename W>
inline void pack_q4_0(uint8_t* dst, W&& w, uint32_t Din, uint32_t Dout, bool is_glu = false) {
    assert(Din % K_SLICE == 0 && Dout % 128 == 0);
    const uint32_t slices = Din / K_SLICE;
    const uint32_t pairs = Dout / 64;
    const int ps_count = (int)(pairs * slices);
    #pragma omp parallel for schedule(static)
    for (int ps = 0; ps < ps_count; ps++) {
        const uint32_t p = (uint32_t)ps / slices, s = (uint32_t)ps % slices;
        uint8_t* pair_dst = dst + ((size_t)p * slices + s) * (2 * Q4_0_BLOCK_BYTES);
        const uint32_t g128 = is_glu ? (8 * (p / 16) + (p & 7)) : (p >> 1);
        const uint32_t b0 = is_glu ? ((p & 8) ? 2u : 0u) : ((p & 1) ? 2u : 0u);
        for (uint32_t bi = 0; bi < 2; bi++) {
            float tile[32][256];
            const uint32_t row_base = 128 * g128 + 32 * (b0 + bi);
            for (uint32_t r = 0; r < 32; r++)
                for (uint32_t k = 0; k < 256; k += 16) {
                    const uint16_t* src = w(row_base + r, K_SLICE * s + k);
                    for (uint32_t j = 0; j < 16; j++) tile[r][k + j] = bf16_to_f32_scalar(src[j]);
                }
            pack_q4_0_block(pair_dst + bi * Q4_0_BLOCK_BYTES, tile);
        }
    }
}

/// Repack pre-packed TEXT_W16 `.w16` tiles (d1:2b on disk) into pair-interleaved SHARE_Q4_0 in RAM.
inline void repack_w16_to_q4_0(uint8_t* dst, const uint8_t* src, uint32_t Din, uint32_t Dout, bool is_glu = false) {
    assert(Din % K_SLICE == 0 && Dout % 128 == 0);
    const uint32_t slices = Din / K_SLICE;
    const uint32_t pairs = Dout / 64;
    const int ps_count = (int)(pairs * slices);
    #pragma omp parallel for schedule(static)
    for (int ps = 0; ps < ps_count; ps++) {
        const uint32_t p = (uint32_t)ps / slices, s = (uint32_t)ps % slices;
        uint8_t* pair_dst = dst + ((size_t)p * slices + s) * (2 * Q4_0_BLOCK_BYTES);
        const uint32_t g128 = is_glu ? (8 * (p / 16) + (p & 7)) : (p >> 1);
        const uint32_t b0 = is_glu ? ((p & 8) ? 2u : 0u) : ((p & 1) ? 2u : 0u);
        const uint8_t* src_kh[2] = {
            src + (((size_t)g128 * slices + s) * 2 + 0) * W16_HALF_BYTES,
            src + (((size_t)g128 * slices + s) * 2 + 1) * W16_HALF_BYTES
        };
        for (uint32_t bi = 0; bi < 2; bi++) {
            float tile[32][256];
            const uint32_t b = b0 + bi;
            for (uint32_t kh = 0; kh < 2; kh++) {
                const uint8_t* sh = src_kh[kh];
                for (uint32_t kt = 0; kt < 16; kt++) {
                    for (uint32_t j = 0; j < 4; j++) {
                        const uint8_t* t72 = sh + ((b * 16 + kt) * 4 + j) * TILE_BYTES;
                        for (uint32_t r = 0; r < 8; r++) {
                            const uint8_t* b9 = t72 + r * 9;
                            const uint8_t e = b9[0];
                            if (e == 0) {
                                std::memset(&tile[8 * j + r][128 * kh + 8 * kt], 0, 8 * sizeof(float));
                            } else {
                                const uint32_t sc_bits = (uint32_t)(e > 6 ? (e - 6) : 0) << 23;
                                float sc_f;
                                std::memcpy(&sc_f, &sc_bits, 4);
                                for (int m = 0; m < 8; m++)
                                    tile[8 * j + r][128 * kh + 8 * kt + m] = (float)(int8_t)b9[1 + m] * sc_f;
                            }
                        }
                    }
                }
            }
            pack_q4_0_block(pair_dst + bi * Q4_0_BLOCK_BYTES, tile);
        }
    }
}

/// Exact AVX-512 CPU matmul against pair-interleaved SHARE_Q4_0 weights (for Layer 22/23 tail skip, small L).
/// `x_bf`: [L][Din] bf16, `y_f32`: [L][Dout] float. When `is_glu`, computes silu(gate)*up -> `y_f32` [L][Dout/2].
template <typename Pool>
inline void matmul_q4_0_cpu(Pool& pool, float* y_f32, const uint16_t* x_bf, const uint8_t* w_q4,
                            int L, uint32_t Din, uint32_t Dout, bool is_glu = false) {
    const uint32_t slices = Din / K_SLICE;
    const __m128i nib = _mm_set1_epi8(0x0F);
    const __m512i v8 = _mm512_set1_epi32(8);
    // Pre-convert x to fp32 once
    std::vector<float> xf((size_t)L * Din);
    for (int l = 0; l < L; l++)
        for (uint32_t k = 0; k < Din; k += 16)
            _mm512_storeu_ps(&xf[(size_t)l * Din + k],
                             _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(x_bf + (size_t)l * Din + k))), 16)));

    auto eval_block = [&](const uint8_t* blk, float* out_l32, size_t out_stride, uint32_t col_off, uint32_t s_idx) {
        const uint16_t* scale = reinterpret_cast<const uint16_t*>(blk);
        const uint8_t* qs = blk + 1024;
        // Process L in batches of up to 8 rows in ZMM registers -> dequantize Q4_0 weights ONCE instead of L times!
        for (int l0 = 0; l0 < L; l0 += 8) {
            const int lb = std::min(8, L - l0);
            __m512 a0[8], a1[8];
            for (int j = 0; j < lb; j++) {
                const float* dst = out_l32 + (size_t)(l0 + j) * out_stride + col_off;
                a0[j] = _mm512_loadu_ps(dst);
                a1[j] = _mm512_loadu_ps(dst + 16);
            }
            for (int g = 0; g < 8; g++) {
                const __m512 s0 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(scale + g * 32))), 16));
                const __m512 s1 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(scale + g * 32 + 16))), 16));
                __m512 q0[8], q1[8];
                for (int j = 0; j < lb; j++) { q0[j] = _mm512_setzero_ps(); q1[j] = _mm512_setzero_ps(); }
                const int c0 = g * 32, c1 = c0 + 32;
                for (int c = c0; c < c1; c++) {
                    const __m128i b8_0 = _mm_loadl_epi64((const __m128i*)(qs + (size_t)c * 8));
                    const __m512 fq0 = _mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_xor_si512(_mm512_cvtepu8_epi32(
                        _mm_unpacklo_epi8(_mm_and_si128(b8_0, nib), _mm_and_si128(_mm_srli_epi16(b8_0, 4), nib))), v8), v8));
                    const __m128i b8_1 = _mm_loadl_epi64((const __m128i*)(qs + (size_t)(256 + c) * 8));
                    const __m512 fq1 = _mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_xor_si512(_mm512_cvtepu8_epi32(
                        _mm_unpacklo_epi8(_mm_and_si128(b8_1, nib), _mm_and_si128(_mm_srli_epi16(b8_1, 4), nib))), v8), v8));
                    const size_t kidx = (size_t)s_idx * K_SLICE + (size_t)c;
                    for (int j = 0; j < lb; j++) {
                        const __m512 xv = _mm512_set1_ps(xf[(size_t)(l0 + j) * Din + kidx]);
                        q0[j] = _mm512_fmadd_ps(xv, fq0, q0[j]);
                        q1[j] = _mm512_fmadd_ps(xv, fq1, q1[j]);
                    }
                }
                for (int j = 0; j < lb; j++) {
                    a0[j] = _mm512_fmadd_ps(q0[j], s0, a0[j]);
                    a1[j] = _mm512_fmadd_ps(q1[j], s1, a1[j]);
                }
            }
            for (int j = 0; j < lb; j++) {
                float* dst = out_l32 + (size_t)(l0 + j) * out_stride + col_off;
                _mm512_storeu_ps(dst, a0[j]);
                _mm512_storeu_ps(dst + 16, a1[j]);
            }
        }
    };

    if (!is_glu) {
        std::memset(y_f32, 0, (size_t)L * Dout * sizeof(float));
        const uint32_t pairs = Dout / 64;
        pool.run(pairs, [&](int64_t p0, int64_t p1, int) {
            for (int64_t p = p0; p < p1; p++) {
                for (uint32_t s = 0; s < slices; s++) {
                    const uint8_t* pb = w_q4 + ((size_t)p * slices + s) * (2 * Q4_0_BLOCK_BYTES);
                    eval_block(pb,                    y_f32, Dout, (uint32_t)(64 * p + 0),  s);
                    eval_block(pb + Q4_0_BLOCK_BYTES, y_f32, Dout, (uint32_t)(64 * p + 32), s);
                }
            }
        }, true, 2);
    } else {
        const uint32_t H_dim = Dout / 2;
        std::vector<float> up((size_t)L * H_dim, 0.0f), gt((size_t)L * H_dim, 0.0f);
        const uint32_t slabs = H_dim / 512;
        pool.run(slabs * 8, [&](int64_t j0, int64_t j1, int) {
            for (int64_t j = j0; j < j1; j++) {
                const uint32_t rn = (uint32_t)(j / 8), c = (uint32_t)(j & 7);
                const uint32_t ch = 512 * rn + 64 * c;
                const uint32_t p_up = 16 * rn + c, p_gt = 16 * rn + 8 + c;
                for (uint32_t s = 0; s < slices; s++) {
                    const uint8_t* pu = w_q4 + ((size_t)p_up * slices + s) * (2 * Q4_0_BLOCK_BYTES);
                    const uint8_t* pg = w_q4 + ((size_t)p_gt * slices + s) * (2 * Q4_0_BLOCK_BYTES);
                    eval_block(pu,                    up.data(), H_dim, ch + 0,  s);
                    eval_block(pu + Q4_0_BLOCK_BYTES, up.data(), H_dim, ch + 32, s);
                    eval_block(pg,                    gt.data(), H_dim, ch + 0,  s);
                    eval_block(pg + Q4_0_BLOCK_BYTES, gt.data(), H_dim, ch + 32, s);
                }
                for (int l = 0; l < L; l++) {
                    const float* ur = &up[(size_t)l * H_dim + ch];
                    const float* gr = &gt[(size_t)l * H_dim + ch];
                    float* yr = &y_f32[(size_t)l * H_dim + ch];
                    for (uint32_t i = 0; i < 64; i++) {
                        const float g = gr[i];
                        yr[i] = ur[i] * (g / (1.0f + std::exp(-g)));
                    }
                }
            }
        }, true, 2);
    }
}

}  // namespace d1_acc16
