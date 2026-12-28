// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#pragma once
/// \file qwen3_5vl_acc16.hpp
/// \brief host side of mm_acc16.xclbin (FLM_Xclbin/dequant_mm_bfp16_acc16_512x1024, the engine's copy of its
///        host/seq_gen.hpp, keep in sync): the prompt matmul with bf16 partial sums between 256-k slices (the MMUL
///        accumulators stay fp32), the x operand in bfp16 from DDR.
///          arg 0: y  bf16 [rows][pitch] (or, act 5, the hidden channels as the next mm's x: hid_bytes)
///          arg 1: x  bfp16 [rows / 8][Din / 8] tiles of 72 B (8 rows x 8 k: per row one exponent byte + 8 int8),
///                    see pack_x, or an act 5 output (x_hid)
///          arg 2: w  Q4_K in the layout load_linear_weights stores (pairs of 32-row blocks interleaved per k slice)
///        A round is 512 rows x 1024 output columns: core (row r, column c) computes rows 128 r .. of the round x
///        columns 128 c .., memtile j returns rows 128 (j % 4) .. x columns 512 (j / 4) ..
///        The vision encoder's vision_mm_acc16.xclbin (the unit's MODEL_TYPE VISION) is at the end: pack_w16, gen_mm_w16.
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <immintrin.h>
#include <omp.h>
#include "typedef.hpp"
#include "npu_utils/npu_instr_utils.hpp"

namespace qwen3_5vl_acc16 {

// RTP addresses (build/xclbins/rtp_addresses.txt of the unit; the same on every core row)
static constexpr uint32_t K_DIV_K_ADDR = 5376;   // Din / 256
static constexpr uint32_t ACT_ADDR     = 5440;   // 0 none, 1 silu, 2 gelu, 3 GLU, 4 x sigmoid(1.702 x), 5 GLU -> bfp16 x,
                                                 // 6 conv1d (SHARE, gen_mm_conv)

static constexpr uint32_t ROUND_M = 512, ROUND_N = 1024, K_SLICE = 256;
static constexpr uint32_t TILE_BYTES = 72;
static constexpr uint32_t QW_BLOCK_WORDS = 4736 / 4;

inline size_t x_bytes(size_t rows, uint32_t Din) { return rows * Din / 8 * 9; }

// pack_x is compute bound: 2048 x 2560 takes 0.44 ms on 4 threads, 0.23 ms on 8 and 0.29 ms on 12 (HX 370, 24
// logical CPUs). With 32 logical CPUs (16 cores) 16 threads are faster: the packs and norms run in short bursts
// between array runs, from cold caches and idle cores (the gated norm's pack at 1k: 0.41 ms on 8, 0.25 ms on 16).
// QWEN35_PACK_THREADS=n overrides.
inline const int PACK_THREADS = [] {
    if (const char* e = std::getenv("QWEN35_PACK_THREADS"); e && atoi(e) > 0) return atoi(e);
    return omp_get_num_procs() >= 32 ? 16 : 8;
}();

/// 16 consecutive bf16 values -> two bfp16 blocks (9 B each) at d0 and d1. Per 8 values the largest biased exponent
/// e, mantissas round(v x 2^(133 - e)) saturated to int8 (round to nearest even); a block with e < 6 is zero.
/// Bit-exact with the unit's acc16::pack_block.
/// pack16u: the same from the 16 values as fp32 bit patterns whose low 16 bits are zero (bf16 << 16)
inline void pack16u(__m512i u, uint8_t* d0, uint8_t* d1) {
    const __m512i e_min = _mm512_set1_epi32(6), e_mask = _mm512_set1_epi32(0xFF), bias = _mm512_set1_epi32(260);
    __m512i e = _mm512_and_si512(_mm512_srli_epi32(u, 23), e_mask);
    // the largest exponent of each 8 lanes
    e = _mm512_max_epu32(e, _mm512_shuffle_epi32(e, _MM_PERM_CDAB));
    e = _mm512_max_epu32(e, _mm512_shuffle_epi32(e, _MM_PERM_BADC));
    e = _mm512_max_epu32(e, _mm512_shuffle_i32x4(e, e, _MM_SHUFFLE(2, 3, 0, 1)));
    const __mmask16 live = _mm512_cmpge_epu32_mask(e, e_min);
    const __m512 scale = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_sub_epi32(bias, e), 23));
    const __m512i q = _mm512_cvt_roundps_epi32(_mm512_mul_ps(_mm512_castsi512_ps(u), scale),
                                               _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m128i mv = _mm512_maskz_cvtsepi32_epi8(live, q);
    const __m512i em = _mm512_maskz_mov_epi32(live, e);
    d0[0] = (uint8_t)_mm_cvtsi128_si32(_mm512_castsi512_si128(em));
    const uint64_t m0 = (uint64_t)_mm_cvtsi128_si64(mv);
    memcpy(d0 + 1, &m0, 8);
    d1[0] = (uint8_t)_mm_cvtsi128_si32(_mm512_extracti32x4_epi32(em, 2));
    const uint64_t m1 = (uint64_t)_mm_extract_epi64(mv, 1);
    memcpy(d1 + 1, &m1, 8);
}
inline void pack16(const uint16_t* src, uint8_t* d0, uint8_t* d1) {
    pack16u(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)src)), 16), d0, d1);
}

/// row r (< 8) of the 8-row group at dst (x_bytes(8, Din)) = the gated norm of x (bf16 [Din]): per head of hd values
/// (hd a multiple of 16, at most 256) y = x w / rms(x), out = bf16(y gate), w (fp32 [hd]) the norm weight. One pass,
/// in registers; bit-exact with memcpy + cpu_func::_gated_norm (the same sum order, divide and truncation) + pack_group.
inline void gated_pack_row(uint8_t* dst, uint32_t r, const bf16* x, const bf16* gate, const float* w, uint32_t Din,
                           uint32_t hd) {
    const __m512i hi = _mm512_set1_epi32((int)0xFFFF0000);
    const uint16_t* xs = (const uint16_t*)x;
    const uint16_t* gs = (const uint16_t*)gate;
    uint8_t* d = dst + r * 9;
    __m512 xv[16];
    for (uint32_t h0 = 0; h0 < Din; h0 += hd) {
        __m512 s = _mm512_setzero_ps();
        for (uint32_t i = 0; i < hd / 16; i++) {
            xv[i] = bf16o_fp32_512(_mm256_loadu_si256((const __m256i*)(xs + h0 + 16 * i)));
            s = _mm512_fmadd_ps(xv[i], xv[i], s);
        }
        const __m512 rms = _mm512_set1_ps(sqrtf(_mm512_reduce_add_ps(s) / (float)hd + 1e-6f));
        for (uint32_t i = 0; i < hd / 16; i++, d += 2 * TILE_BYTES) {
            const __m512 y = _mm512_div_ps(_mm512_mul_ps(_mm512_loadu_ps(w + 16 * i), xv[i]), rms);
            const __m512 g = bf16o_fp32_512(_mm256_loadu_si256((const __m256i*)(gs + h0 + 16 * i)));
            pack16u(_mm512_and_si512(_mm512_castps_si512(_mm512_mul_ps(y, g)), hi), d, d + TILE_BYTES);
        }
    }
}

/// n (<= 8) rows of an 8-row group at dst = gated norm of x (stride xs) and gate (stride gs), heads of hd values normed
/// with w (fp32 [hd]); padding rows [n, 8) are zeroed inline. Head-outer tiling keeps w and the head's dst (1152 B for
/// hd=128) L1D-resident across all n rows and uses inv_rms multiply instead of per-vector divide.
inline void gated_pack_group(uint8_t* dst, int n, const bf16* x_base, size_t xs, const bf16* gate_base, size_t gs,
                             const float* w, uint32_t Din, uint32_t hd) {
    assert(hd % 16 == 0 && hd <= 256 && Din % hd == 0 && n >= 0 && n <= 8);
    const __m512i hi = _mm512_set1_epi32((int)0xFFFF0000);
    __m512 wv[16], xv[16];
    for (uint32_t i = 0; i < hd / 16; i++) wv[i] = _mm512_loadu_ps(w + 16 * i);
    for (uint32_t h0 = 0; h0 < Din; h0 += hd) {
        uint8_t* dh = dst + (size_t)(h0 / 8) * TILE_BYTES;
        for (int r = 0; r < n; r++) {
            const uint16_t* xr = (const uint16_t*)(x_base + (size_t)r * xs) + h0;
            const uint16_t* gr = (const uint16_t*)(gate_base + (size_t)r * gs) + h0;
            __m512 s = _mm512_setzero_ps();
            for (uint32_t i = 0; i < hd / 16; i++) {
                xv[i] = bf16o_fp32_512(_mm256_loadu_si256((const __m256i*)(xr + 16 * i)));
                s = _mm512_fmadd_ps(xv[i], xv[i], s);
            }
            const __m512 inv_rms = _mm512_set1_ps(1.0f / sqrtf(_mm512_reduce_add_ps(s) / (float)hd + 1e-6f));
            uint8_t* d = dh + r * 9;
            for (uint32_t i = 0; i < hd / 16; i++, d += 2 * TILE_BYTES) {
                const __m512 y = _mm512_mul_ps(_mm512_mul_ps(wv[i], xv[i]), inv_rms);
                const __m512 g = bf16o_fp32_512(_mm256_loadu_si256((const __m256i*)(gr + 16 * i)));
                pack16u(_mm512_and_si512(_mm512_castps_si512(_mm512_mul_ps(y, g)), hi), d, d + TILE_BYTES);
            }
        }
        if (n < 8) {
            for (uint32_t kt = 0; kt < hd / 8; kt++)
                memset(dh + (size_t)kt * TILE_BYTES + n * 9, 0, (size_t)(8 - n) * 9);
        }
    }
}

/// n (<= 8) rows of an 8-row group at dst (x_bytes(8, D)) = rms_norm(x, w), optionally doing x += add in place first,
/// and writing bf16 normed rows to h_out when non-null; padding rows [n, 8) are zeroed in dst (and h_out).
/// K-tiled in 256-col blocks (4 rows at a time) so dst (2.3 KB/tile) and w stay L1D-resident without 4K-alias conflicts
/// and each dst cache line is written once; bit-exact with norm_pack_row.
inline void norm_pack_group(uint8_t* dst, int n, bf16* x_base, const bf16* add_base, const bf16* w, bf16* h_base, uint32_t D) {
    assert(D % 16 == 0 && n >= 0 && n <= 8);
    const __m512i hi = _mm512_set1_epi32((int)0xFFFF0000);
    float inv_rms_v[8];
    for (int r = 0; r < n; r++) {
        bf16* x = x_base + (size_t)r * D;
        __m512 sum_xx = _mm512_setzero_ps();
        if (add_base) {
            const bf16* add = add_base + (size_t)r * D;
            for (uint32_t i = 0; i < D; i += 16) {
                __m512 av = bf16o_fp32_512(_mm256_loadu_si256((const __m256i*)(add + i)));
                __m512 xv = bf16o_fp32_512(_mm256_loadu_si256((const __m256i*)(x + i)));
                __m512 s = _mm512_add_ps(av, xv);
                __m512i sb = _mm512_castps_si512(s);
                _mm256_storeu_si256((__m256i*)(x + i), _mm512_cvtepi32_epi16(_mm512_srli_epi32(sb, 16)));
                __m512 xt = _mm512_castsi512_ps(_mm512_and_si512(sb, hi));
                sum_xx = _mm512_fmadd_ps(xt, xt, sum_xx);
            }
        } else {
            for (uint32_t i = 0; i < D; i += 16) {
                __m512 xv = bf16o_fp32_512(_mm256_loadu_si256((const __m256i*)(x + i)));
                sum_xx = _mm512_fmadd_ps(xv, xv, sum_xx);
            }
        }
        inv_rms_v[r] = 1.0f / sqrtf(_mm512_reduce_add_ps(sum_xx) / (float)D + 1e-6f);
    }
    constexpr uint32_t KT = 256;
    for (uint32_t i0 = 0; i0 < D; i0 += KT) {
        const uint32_t i1 = std::min(D, i0 + KT);
        for (int rb = 0; rb < n; rb += 4) {
            const int re = std::min(n, rb + 4);
            uint8_t* dt = dst + (size_t)(i0 / 8) * TILE_BYTES;
            if (h_base) {
                for (uint32_t i = i0; i < i1; i += 16, dt += 2 * TILE_BYTES) {
                    const __m512 wv = bf16o_fp32_512(_mm256_loadu_si256((const __m256i*)(w + i)));
                    for (int r = rb; r < re; r++) {
                        const __m512 xv = bf16o_fp32_512(_mm256_loadu_si256((const __m256i*)(x_base + (size_t)r * D + i)));
                        const __m512 yv = _mm512_mul_ps(_mm512_mul_ps(wv, xv), _mm512_set1_ps(inv_rms_v[r]));
                        const __m512i yb = _mm512_castps_si512(yv);
                        _mm256_storeu_si256((__m256i*)(h_base + (size_t)r * D + i), _mm512_cvtepi32_epi16(_mm512_srli_epi32(yb, 16)));
                        pack16u(_mm512_and_si512(yb, hi), dt + r * 9, dt + TILE_BYTES + r * 9);
                    }
                }
            } else {
                for (uint32_t i = i0; i < i1; i += 16, dt += 2 * TILE_BYTES) {
                    const __m512 wv = bf16o_fp32_512(_mm256_loadu_si256((const __m256i*)(w + i)));
                    for (int r = rb; r < re; r++) {
                        const __m512 xv = bf16o_fp32_512(_mm256_loadu_si256((const __m256i*)(x_base + (size_t)r * D + i)));
                        const __m512 yv = _mm512_mul_ps(_mm512_mul_ps(wv, xv), _mm512_set1_ps(inv_rms_v[r]));
                        pack16u(_mm512_and_si512(_mm512_castps_si512(yv), hi), dt + r * 9, dt + TILE_BYTES + r * 9);
                    }
                }
            }
        }
        if (n < 8) {
            for (uint32_t kt = i0 / 8; kt < i1 / 8; kt++)
                memset(dst + (size_t)kt * TILE_BYTES + n * 9, 0, (size_t)(8 - n) * 9);
        }
    }
    if (h_base && n < 8) memset(h_base + (size_t)n * D, 0, (size_t)(8 - n) * D * sizeof(bf16));
}

/// row r (< 8) of the 8-row group at dst (x_bytes(8, D)) = bf16(a * b) packed directly into bfp16 tiles.
/// Bit-exact with cpu_func::_elementwise_mul + pack_group (D a multiple of 16).
inline void mul_pack_row(uint8_t* dst, uint32_t r, const bf16* a, const bf16* b, uint32_t D) {
    assert(D % 16 == 0);
    const __m512i hi = _mm512_set1_epi32((int)0xFFFF0000);
    uint8_t* d = dst + r * 9;
    for (uint32_t i = 0; i < D; i += 16, d += 2 * TILE_BYTES) {
        __m512 av = bf16o_fp32_512(_mm256_loadu_si256((const __m256i*)(a + i)));
        __m512 bv = bf16o_fp32_512(_mm256_loadu_si256((const __m256i*)(b + i)));
        pack16u(_mm512_and_si512(_mm512_castps_si512(_mm512_mul_ps(av, bv)), hi), d, d + TILE_BYTES);
    }
}

/// n (<= 8) rows of an 8-row group at dst (x_bytes(8, D)) = bf16(a * b) packed directly into bfp16 tiles;
/// K-tiled in 256-col blocks (4 rows at a time) to avoid 4K-alias conflicts, padding rows [n, 8) zeroed inline.
inline void mul_pack_group(uint8_t* dst, int n, const bf16* a_base, const bf16* b_base, uint32_t D) {
    assert(D % 16 == 0 && n >= 0 && n <= 8);
    const __m512i hi = _mm512_set1_epi32((int)0xFFFF0000);
    constexpr uint32_t KT = 256;
    for (uint32_t i0 = 0; i0 < D; i0 += KT) {
        const uint32_t i1 = std::min(D, i0 + KT);
        for (int rb = 0; rb < n; rb += 4) {
            const int re = std::min(n, rb + 4);
            uint8_t* dt = dst + (size_t)(i0 / 8) * TILE_BYTES;
            for (uint32_t i = i0; i < i1; i += 16, dt += 2 * TILE_BYTES) {
                for (int r = rb; r < re; r++) {
                    const __m512 av = bf16o_fp32_512(_mm256_loadu_si256((const __m256i*)(a_base + (size_t)r * D + i)));
                    const __m512 bv = bf16o_fp32_512(_mm256_loadu_si256((const __m256i*)(b_base + (size_t)r * D + i)));
                    pack16u(_mm512_and_si512(_mm512_castps_si512(_mm512_mul_ps(av, bv)), hi), dt + r * 9, dt + TILE_BYTES + r * 9);
                }
            }
        }
        if (n < 8) {
            for (uint32_t kt = i0 / 8; kt < i1 / 8; kt++)
                memset(dst + (size_t)kt * TILE_BYTES + n * 9, 0, (size_t)(8 - n) * 9);
        }
    }
}

/// 8 rows of x (bf16 [8][Din], row major) -> their x_bytes(8, Din) bytes of the x operand (Din a multiple of 16)
inline void pack_group(uint8_t* dst, const bf16* x, uint32_t Din) {
    assert(Din % 16 == 0);
    constexpr uint32_t KT = 256;
    for (uint32_t i0 = 0; i0 < Din; i0 += KT) {
        const uint32_t i1 = std::min(Din, i0 + KT);
        for (uint32_t r = 0; r < 8; r++) {
            const uint16_t* src = (const uint16_t*)x + (size_t)r * Din + i0;
            uint8_t* d = dst + (size_t)(i0 / 8) * TILE_BYTES + r * 9;
            for (uint32_t i = i0; i < i1; i += 16, src += 16, d += 2 * TILE_BYTES) pack16(src, d, d + TILE_BYTES);
        }
    }
}

/// rows [0, rows) of x (bf16 [.][Din]) -> the x operand (rows a multiple of 8)
inline void pack_x(uint8_t* dst, const bf16* x, uint32_t rows, uint32_t Din, int threads) {
    assert(rows % 8 == 0);
    #pragma omp parallel for num_threads(threads) schedule(static)
    for (int g = 0; g < (int)(rows / 8); g++) pack_group(dst + g * x_bytes(8, Din), x + (size_t)8 * g * Din, Din);
}

// GLU into bfp16 x (act 5): the hidden channels leave as the x operand of the next mm (x_hid), in regions of
// 128 KB, one per 128 rows and 256 channel k slice: [core q 4][row 128][256 B], where the 128 x 64 channels of q
// are the 8 tiles (8 rows x 8 k, 72 B) of each 8 rows at the start of their 2 KB.
static constexpr uint32_t HID_REGION_BYTES = 128 * 1024;
inline size_t hid_bytes(size_t rows, uint32_t channels) { return rows / 128 * (channels / K_SLICE) * HID_REGION_BYTES; }

// mm_acc16s.xclbin (the unit's MODEL_TYPE SHARE build): the 4 cores of a column split the n of its 128 (256 m x 64 n
// each) and share their dequantized blocks; memtile c returns rows 256 (c % 2) .. of the round x the 256 columns of
// core columns 2 (c / 2) .. Its act 5 output writes compact 72 KB regions, one per 256 rows and 256 channel k slice:
// [channel block 8 (32 each)][m8 group 32][288 B], followed by a shared 92 KB scratch tail for the 184 unused memtile rows.
static constexpr uint32_t HID_REGION_BYTES_S = 72 * 1024;
static constexpr uint32_t HID_SCRATCH_WORDS_S = 23552;
inline size_t hid_bytes_s(size_t rows, uint32_t channels) {
    return rows / 256 * (channels / K_SLICE) * HID_REGION_BYTES_S + (size_t)HID_SCRATCH_WORDS_S * 4;
}

/// one output segment: `cols` output columns (a multiple of 1024) written at element `base` of y with row pitch
/// `pitch` (0: cols)
struct seg { uint32_t cols; size_t base; uint32_t pitch = 0; };

/// can the unit compute rows x Din -> Dout with act (Dout = the weight rows, the sum of the segments' cols)
inline bool supports(uint32_t rows, uint32_t Din, uint32_t Dout, int act) {
    const bool glu = act == 3 || act == 5 || act == 7;
    if (rows % ROUND_M || Din % K_SLICE || act < 0 || act > 7 || act == 4 || act == 6) return false;
    // the weight BD repeats once per k slice, and a BD repeats fewer than 64 times (npu_dma_memcpy_nd exits)
    if (Din / K_SLICE >= 64) return false;
    if (Dout % ROUND_N && !(Dout % ROUND_N == 512 && !glu && Dout >= 3 * 512)) return false;
    return true;
}

/// rows a multiple of 512, Din of 256 (below 64 x 256), Dout (weight rows) of 1024, or of 512 and >= 1536 when act != 3 / 5;
/// offsets in bytes (w, x) / elements (y)
///   act 0 none, 1 silu: y[:, n] = act(x . w[n]); several segments (act 0, every one a multiple of 1024 columns)
///   act 5: GLU, weights in slabs [up 512 | gate 512] (as load_linear_weights stores the up/gate projection), y =
///          the Dout / 2 hidden channels as bfp16 x in hid_bytes(rows, Dout / 2) at element segs[0].base of arg 0
///          (one segment of Dout / 2 columns; its pitch is unused)
///   x_hid: x is such an act 5 output with Din channels (at x_offset)
/// Every round has the same DMAs as a plain one (only addresses and strides change):
///   GLU: core column c of slab s gets the up pair 16 s + c and the gate pair 16 s + 8 + c (64 channels each)
///   Dout % 1024 == 512: per 512 rows a first round computes columns 0-511 (core columns 0-3, memtiles 0-3);
///   core columns 4-7 repeat that work and memtiles 4-7 write it to columns 1024-1535, which the same shim
///   channel overwrites in the next round. The full rounds then cover columns 512 ..
/// share: for mm_acc16s.xclbin (same weights and rounds; x, y and act 5 / x_hid patterns of HID_REGION_BYTES_S)
inline void gen_mm(npu_sequence* seq, const uint32_t rows, const uint32_t Din, std::vector<seg> segs,
                   const size_t w_offset, const int act, const size_t x_offset = 0, const bool x_hid = false,
                   const bool share = false) {
    static constexpr npu_tiles IT[8] = {IT0, IT1, IT2, IT3, IT4, IT5, IT6, IT7};
    uint32_t Dout = 0;
    for (auto& s : segs) { if (s.pitch == 0) s.pitch = s.cols; Dout += s.cols; }
    const bool glu = act == 3 || act == 5 || act == 7, half = Dout % ROUND_N == 512;
    assert(supports(rows, Din, Dout, act) && act != 3 && act != 2);
    assert(segs.size() == 1 || (act == 0 && !half));
    assert(!x_hid || Din / K_SLICE <= 64);   // the slices are the x BD's repeat count
    assert(w_offset % 4 == 0 && x_offset % 4 == 0);
    for (auto& s : segs) assert(s.pitch >= s.cols && s.pitch % 2 == 0 && s.base % 2 == 0 && (segs.size() == 1 || s.cols % ROUND_N == 0));
    // the segment of an output column (a memtile's 512 columns stay in one) and its first column; the half
    // round's duplicate columns (Dout .. Dout + 511, single segment) count as the last segment's
    auto seg_of = [&](uint32_t col, uint32_t& c0) -> const seg& {
        c0 = 0;
        for (size_t i = 0; i + 1 < segs.size(); i++) { if (col < c0 + segs[i].cols) return segs[i]; c0 += segs[i].cols; }
        return segs.back();
    };
    const uint32_t slices = Din / K_SLICE;            // = Q4_K blocks per weight row block
    const uint32_t pair_words = 2 * QW_BLOCK_WORDS;   // two vertically interleaved blocks of one k slice
    const uint32_t pair_all_k = slices * pair_words;  // one pair of row blocks (64 weight rows), all k slices
    const uint32_t x_row8_words = Din / 8 * TILE_BYTES / 4;

    seq->clear_cmds();
    for (int row = 2; row < 6; row++)
        for (uint32_t col = 0; col < 8; col++) {
            seq->rtp_write(get_tile(row, col), K_DIV_K_ADDR, slices);
            seq->rtp_write(get_tile(row, col), ACT_ADDR, act);
        }

    // one round: per column c the weights of core column c (pairs `pair(c)` and + `pair_step`) and the y of
    // memtile c (rows 128 (c % 4) .., 512 columns from `col(c)`)
    uint32_t round = 0;
    auto emit = [&](uint32_t rm, auto pair, uint32_t pair_step, auto col) {
        const uint32_t bd_offset = (round % 2) * 8;
        const npu_bd_id y_bd = npu_bd_id(0 + bd_offset), x_bd = npu_bd_id(1 + bd_offset), w_bd = npu_bd_id(2 + bd_offset);
        const npu_bd_id y2_bd = npu_bd_id(3 + bd_offset);
        for (uint32_t c = 0; c < 8; c++) {
            // per k slice the 4 blocks in order (first pair: blocks 0, 1; second pair: blocks 2, 3)
            const uint32_t w_word = (uint32_t)(w_offset / 4) + pair(c) * pair_all_k;
            seq->npu_dma_memcpy_nd(4, 2, MM2S, IT[c], w_bd, it_channel_1,
                {0, 0, 0, w_word}, {slices, 2, 4, pair_words / 4}, {pair_words, pair_step * pair_all_k, pair_words / 4, 1},
                -1, 0, false, aggressive_cache);
            if (share) {
                // memtile c: rows 256 (c % 2) .., the columns of core columns 2 a, 2 a + 1 (a = c / 2)
                const uint32_t a = c / 2, ycol = col(2 * a) + 256 * (a % 2);
                if (act == 5 || act == 7) {
                    // region of rows 256 (2 rm + c % 2) .., channel slice ycol / 512, half a % 2: first 72 rows hold
                    // the 4 cores' compact 9216 B bfp16 tiles; act==5 drains the remaining 184 rows into scratch tail,
                    // act==7 (mm_glu) has a 72-row compact MemTile y_out so zero scratch drain is needed.
                    const uint32_t region = (2 * rm + c % 2) * (Dout / 512) + ycol / 512;
                    const uint32_t y_word = (uint32_t)(segs[0].base / 2) + region * (HID_REGION_BYTES_S / 4) + (a % 2) * (HID_REGION_BYTES_S / 8);
                    seq->npu_dma_memcpy_nd(4, 0, S2MM, IT[c], y_bd, it_channel_0,
                        {0, 0, 0, y_word}, {1, 72, 4, 32}, {0, 32, HID_REGION_BYTES_S / 32, 1}, -1, 0, true);
                    if (act == 5) {
                        const uint32_t s_word = (uint32_t)(segs[0].base / 2) + (rows / 256) * (Dout / 512) * (HID_REGION_BYTES_S / 4);
                        seq->npu_dma_memcpy_nd(4, 0, S2MM, IT[c], y2_bd, it_channel_0,
                            {0, 0, 0, s_word}, {1, 1, 1, HID_SCRATCH_WORDS_S}, {0, 0, 0, 1}, -1, 0, true);
                    }
                } else {
                    const uint32_t row = ROUND_M * rm + 256 * (c % 2);
                    uint32_t c0;
                    const seg& s = seg_of(ycol, c0);
                    seq->npu_dma_memcpy_nd(2, 0, S2MM, IT[c], y_bd, it_channel_0,
                        {0, 0, 0, (uint32_t)(s.base + (size_t)row * s.pitch + (ycol - c0))}, {1, 1, 256, 256}, {0, 0, s.pitch, 1},
                        -1, 0, true);
                }
            } else if (act == 5) {
                // the region of rows 128 (4 rm + c % 4) .., channel slice col(c) / 512: per row the 4 cores'
                // 256 B to their 32 KB quarters
                const uint32_t region = (4 * rm + c % 4) * (Dout / 512) + col(c) / 512;
                const uint32_t y_word = (uint32_t)(segs[0].base / 2) + region * (HID_REGION_BYTES / 4);
                seq->npu_dma_memcpy_nd(4, 0, S2MM, IT[c], y_bd, it_channel_0,
                    {0, 0, 0, y_word}, {1, 128, 4, 64}, {0, 64, 8192, 1}, -1, 0, true);
            } else {
                const uint32_t row = ROUND_M * rm + 128 * (c % 4), cc = col(c);
                uint32_t c0;
                const seg& s = seg_of(cc, c0);
                seq->npu_dma_memcpy_nd(2, 0, S2MM, IT[c], y_bd, it_channel_0,
                    {0, 0, 0, (uint32_t)(s.base + (size_t)row * s.pitch + (cc - c0))}, {1, 1, 128, 512}, {0, 0, s.pitch, 1},
                    -1, 0, true);
            }
        }
        for (uint32_t i = 0; i < 4; i++) {
            // core row i: 16 row groups of 8 x [k slice][group][32 tiles]
            // (share Way 1: all 32 groups of row pair i / 2, split by k half i % 2)
            if (share && x_hid) {
                const uint32_t x_word = (uint32_t)(x_offset / 4) + (2 * rm + i / 2) * slices * (HID_REGION_BYTES_S / 4) + (i % 2) * (HID_REGION_BYTES_S / 8);
                seq->npu_dma_memcpy_nd(4, 1, MM2S, IT[2 * i], x_bd, it_channel_0,
                    {0, 0, 0, x_word}, {slices, 32, 4, 4 * TILE_BYTES / 4}, {HID_REGION_BYTES_S / 4, 4 * TILE_BYTES / 4, HID_REGION_BYTES_S / 32, 1});
            } else if (share) {
                const uint32_t x_word = (uint32_t)(x_offset / 4) + (64 * rm + 32 * (i / 2)) * x_row8_words + (i % 2) * (16 * TILE_BYTES / 4);
                seq->npu_dma_memcpy_nd(4, 1, MM2S, IT[2 * i], x_bd, it_channel_0,
                    {0, 0, 0, x_word}, {1, slices, 32, 16 * TILE_BYTES / 4}, {0, 32 * TILE_BYTES / 4, x_row8_words, 1});
            } else if (x_hid) {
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
            for (uint32_t c = 0; c < 8; c++) {
                seq->npu_dma_wait(IT[c], S2MM, it_channel_0);
                if (share && act == 5) seq->npu_dma_wait(IT[c], S2MM, it_channel_0);
            }
        round++;
    };

    const uint32_t rounds_m = rows / ROUND_M, rounds_n = Dout / ROUND_N;
    const uint32_t col0 = half ? 512 : 0, pair0 = half ? 8 : 0;
    // rn-outer keeps one weight slice (~2.4-4.7 MB) hot in L3 across all rm rounds instead of streaming the full
    // projection weight matrix rounds_m times from DRAM; QWEN35_NO_RN_OUTER=1 restores the rm-outer order
    static const bool rn_outer = std::getenv("QWEN35_NO_RN_OUTER") == nullptr;
    if (rn_outer && rounds_m > 1 && rounds_n > 1) {
        if (half)
            for (uint32_t rm = 0; rm < rounds_m; rm++)
                emit(rm, [](uint32_t c) { return 2 * (c % 4); }, 1, [](uint32_t c) { return c < 4 ? 0u : 1024u; });
        for (uint32_t rn = 0; rn < rounds_n; rn++) {
            for (uint32_t rm = 0; rm < rounds_m; rm++) {
                if (glu)
                    emit(rm, [&](uint32_t c) { return 16 * rn + c; }, 8, [&](uint32_t c) { return ROUND_N * rn + 512 * (c / 4); });
                else
                    emit(rm, [&](uint32_t c) { return pair0 + 16 * rn + 2 * c; }, 1,
                         [&](uint32_t c) { return col0 + ROUND_N * rn + 512 * (c / 4); });
            }
        }
    } else {
        for (uint32_t rm = 0; rm < rounds_m; rm++) {
            if (half)
                emit(rm, [](uint32_t c) { return 2 * (c % 4); }, 1, [](uint32_t c) { return c < 4 ? 0u : 1024u; });
            for (uint32_t rn = 0; rn < rounds_n; rn++) {
                if (glu)
                    emit(rm, [&](uint32_t c) { return 16 * rn + c; }, 8, [&](uint32_t c) { return ROUND_N * rn + 512 * (c / 4); });
                else
                    emit(rm, [&](uint32_t c) { return pair0 + 16 * rn + 2 * c; }, 1,
                         [&](uint32_t c) { return col0 + ROUND_N * rn + 512 * (c / 4); });
            }
        }
    }
    for (uint32_t c = 0; c < 8; c++) {
        seq->npu_dma_wait(IT[c], S2MM, it_channel_0);
        if (share && act == 5) seq->npu_dma_wait(IT[c], S2MM, it_channel_0);
    }
    seq->cmds2seq();
}

// ---- act 6 of mm_acc16s.xclbin: projection + causal conv1d (4 taps) + silu (+ per-128-channel l2 norm) ----
//   y[l, n] = silu(sum_j tap[j][n] p[l - 3 + j, n]), p = x . w (rows -3 .. -1: the history in arg 3); for
//   n < 1024 l2_rounds every 128 channels then times 1 / sqrt(sum of squares + 1e-6)
//   arg 3: per round n and core column c (channels 1024 rn + 128 c ..) a cell of CONV_TAP_CELL bytes: 4 rows of
//   CONV_TAP_ROW, row r for core row r (channels + 64 (r % 2) .., 64): taps [t 8][tap 4][n 8] bf16 times 0.5 (512 B),
//   then rows 0 / 1 only: the history rows -3 .. -1 [t 8][row 3][n 8] bf16 (384 B); conv_tap_offset
// rows: a multiple of 512; valid (1 .. 509): the rows of the last 512; output rows valid .. valid + 2 of the last
// round keep p raw (the conv state, when x rows there repeat the last 3 valid rows). Din of 256, Dout of 1024.
static constexpr uint32_t CONV_TAP_ROW = 1184, CONV_TAP_CELL = 4 * CONV_TAP_ROW + 12;
inline size_t conv_tap_bytes(uint32_t Dout) { return (size_t)Dout / 128 * CONV_TAP_CELL; }
inline size_t conv_tap_offset(uint32_t rn, uint32_t c, uint32_t r) { return ((size_t)rn * 8 + c) * CONV_TAP_CELL + (size_t)r * CONV_TAP_ROW; }

/// can act 6 compute L rows (Dout channels, the first 1024 l2_rounds normed).
/// For L % 512 in 1..509, the NPU writes the 3 raw conv-state rows at output rows L..L+2.
/// For L % 512 in {0, 510, 511}, the NPU computes all L rows (valid = L % 512 ? L % 512 : 512)
/// and the host computes the 3 raw conv-state rows overlapped with deltanet (conv_state_tail_q4k).
inline bool supports_conv(uint32_t L, uint32_t Din, uint32_t Dout, uint32_t l2_rounds) {
    static const bool no_conv_tail = std::getenv("QWEN35_NO_CONV_TAIL") != nullptr;
    if (L < 3 || Din % K_SLICE != 0 || Dout % ROUND_N != 0 || l2_rounds > Dout / ROUND_N) return false;
    if (no_conv_tail && (L % ROUND_M == 0 || L % ROUND_M > ROUND_M - 3)) return false;
    return true;
}

/// True when act 6 cannot fit all 3 raw conv-state rows in the last 512-row round (L % 512 in {0, 510, 511}).
inline bool conv_needs_host_tail(uint32_t L) {
    const uint32_t rem = L % ROUND_M;
    return rem == 0 || rem > ROUND_M - 3;
}

/// Compute nr (<= 3) raw projection rows out[r][0..Dout) = x_rows[r][0..Din) @ W^T from Q4NX Q4_K weights
/// stored at w_base (reorder_cpy vertical_blocks=2 layout: pairs of 32x256 blocks interleaved per 256-k slice).
/// Used to populate the 3-row conv1d state when L % 512 in {0, 510, 511}, overlapped with the NPU deltanet run.
template <int NR>
inline void conv_state_tail_q4k_impl(bf16* out, const bf16* x_rows, const uint8_t* w_base,
                                     uint32_t Din, uint32_t Dout) {
    constexpr uint32_t BLK_BYTES = 4736;
    const uint32_t slices = Din / K_SLICE;
    const int n_pairs = (int)(Dout / 64);
    std::vector<float> xf_buf((size_t)NR * Din);
    for (int r = 0; r < NR; r++) {
        float* xf_r = xf_buf.data() + (size_t)r * Din;
        for (uint32_t k = 0; k < Din; k += 16) {
            __m512 v = bf16o_fp32_512(_mm256_loadu_si256((const __m256i*)(x_rows + (size_t)r * Din + k)));
            _mm512_storeu_ps(xf_r + k, v);
        }
    }
    const uint32_t n_groups = Din / 32;
    std::vector<float> xsum_buf((size_t)NR * n_groups);
    for (int r = 0; r < NR; r++) {
        const float* xf_r = xf_buf.data() + (size_t)r * Din;
        float* xs_r = xsum_buf.data() + (size_t)r * n_groups;
        for (uint32_t g = 0; g < n_groups; g++) {
            __m512 s = _mm512_add_ps(_mm512_loadu_ps(xf_r + g * 32), _mm512_loadu_ps(xf_r + g * 32 + 16));
            xs_r[g] = _mm512_reduce_add_ps(s);
        }
    }
    const float* xf_ptr = xf_buf.data();
    const float* xsum_ptr = xsum_buf.data();
    const __m128i nib_mask = _mm_set1_epi8(0x0F);
    #pragma omp parallel for num_threads(PACK_THREADS) schedule(static)
    for (int p = 0; p < n_pairs; p++) {
        const uint8_t* pair_base = w_base + (size_t)p * slices * 2 * BLK_BYTES;
        for (int h = 0; h < 2; h++) {
            const uint32_t out_col = (uint32_t)p * 64 + (uint32_t)h * 32;
            __m512 acc0[NR], acc1[NR];
            for (int r = 0; r < NR; r++) { acc0[r] = _mm512_setzero_ps(); acc1[r] = _mm512_setzero_ps(); }
            for (uint32_t s = 0; s < slices; s++) {
                const uint8_t* blk = pair_base + ((size_t)s * 2 + (size_t)h) * BLK_BYTES;
                const uint8_t* sc = blk;
                const uint8_t* mi = blk + 256;
                const uint8_t* qs = blk + 512;
                const uint16_t* S_bf = (const uint16_t*)(blk + 4608);
                const uint16_t* M_bf = (const uint16_t*)(blk + 4672);
                const __m512 S0 = bf16o_fp32_512(_mm256_loadu_si256((const __m256i*)S_bf));
                const __m512 S1 = bf16o_fp32_512(_mm256_loadu_si256((const __m256i*)(S_bf + 16)));
                const __m512 M0 = bf16o_fp32_512(_mm256_loadu_si256((const __m256i*)M_bf));
                const __m512 M1 = bf16o_fp32_512(_mm256_loadu_si256((const __m256i*)(M_bf + 16)));
                for (uint32_t g = 0; g < 8; g++) {
                    const __m512 d0 = _mm512_mul_ps(S0, _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)(sc + g * 32)))));
                    const __m512 d1 = _mm512_mul_ps(S1, _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)(sc + g * 32 + 16)))));
                    const __m512 m0 = _mm512_mul_ps(M0, _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)(mi + g * 32)))));
                    const __m512 m1 = _mm512_mul_ps(M1, _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)(mi + g * 32 + 16)))));
                    __m512 qsum0[NR], qsum1[NR];
                    for (int r = 0; r < NR; r++) { qsum0[r] = _mm512_setzero_ps(); qsum1[r] = _mm512_setzero_ps(); }
                    const uint32_t k0 = s * K_SLICE + g * 32;
                    for (uint32_t i = 0; i < 32; i++) {
                        const uint32_t c = g * 32 + i;
                        const __m128i qb = _mm_loadu_si128((const __m128i*)(qs + c * 16));
                        const __m128i lo = _mm_and_si128(qb, nib_mask);
                        const __m128i hi = _mm_and_si128(_mm_srli_epi16(qb, 4), nib_mask);
                        const __m128i r0_15  = _mm_unpacklo_epi8(lo, hi);
                        const __m128i r16_31 = _mm_unpackhi_epi8(lo, hi);
                        const __m512 q0 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(r0_15));
                        const __m512 q1 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(r16_31));
                        for (int r = 0; r < NR; r++) {
                            const __m512 xv = _mm512_set1_ps(xf_ptr[(size_t)r * Din + k0 + i]);
                            qsum0[r] = _mm512_fmadd_ps(q0, xv, qsum0[r]);
                            qsum1[r] = _mm512_fmadd_ps(q1, xv, qsum1[r]);
                        }
                    }
                    const uint32_t gg = s * 8 + g;
                    for (int r = 0; r < NR; r++) {
                        acc0[r] = _mm512_fmadd_ps(d0, qsum0[r], _mm512_fmadd_ps(m0, _mm512_set1_ps(xsum_ptr[(size_t)r * n_groups + gg]), acc0[r]));
                        acc1[r] = _mm512_fmadd_ps(d1, qsum1[r], _mm512_fmadd_ps(m1, _mm512_set1_ps(xsum_ptr[(size_t)r * n_groups + gg]), acc1[r]));
                    }
                }
            }
            for (int r = 0; r < NR; r++) {
                bf16* dst = out + (size_t)r * Dout + out_col;
                _mm256_storeu_si256((__m256i*)dst, f32o_bf16_512(acc0[r]));
                _mm256_storeu_si256((__m256i*)(dst + 16), f32o_bf16_512(acc1[r]));
            }
        }
    }
}

inline void conv_state_tail_q4k(bf16* out, const bf16* x_rows, int nr, const uint8_t* w_base,
                                uint32_t Din, uint32_t Dout) {
    if (nr == 1) conv_state_tail_q4k_impl<1>(out, x_rows, w_base, Din, Dout);
    else if (nr == 2) conv_state_tail_q4k_impl<2>(out, x_rows, w_base, Din, Dout);
    else conv_state_tail_q4k_impl<3>(out, x_rows, w_base, Din, Dout);
}

/// arg 3's taps (or with hist, the history rows -3 .. -1 instead): tap bf16 [4][Dout], hist bf16 [3][Dout]
inline void conv_fill(uint8_t* dst, const bf16* tap, const bf16* hist, uint32_t Dout) {
    for (uint32_t rn = 0; rn < Dout / ROUND_N; rn++)
        for (uint32_t c = 0; c < 8; c++)
            for (uint32_t r = 0; r < (hist ? 2u : 4u); r++) {
                bf16* p = (bf16*)(dst + conv_tap_offset(rn, c, r));
                const uint32_t ch0 = ROUND_N * rn + 128 * c + 64 * (r % 2);
                for (uint32_t t = 0; t < 8; t++)
                    for (uint32_t n = 0; n < 8; n++) {
                        const uint32_t ch = ch0 + 8 * t + n;
                        if (hist)
                            for (uint32_t h = 0; h < 3; h++) p[256 + (t * 3 + h) * 8 + n] = hist[(size_t)h * Dout + ch];
                        else
                            for (uint32_t j = 0; j < 4; j++) p[(t * 4 + j) * 8 + n] = bf16(0.5f * (float)tap[(size_t)j * Dout + ch]);
                    }
            }
}

/// rows a multiple of 512, valid = the rows of the last 512 (supports_conv); offsets in bytes (w, x, taps) /
/// elements (y, row pitch Dout). Rounds n outer, m inner (the conv runs down the rows of the same channels).
inline void gen_mm_conv(npu_sequence* seq, const uint32_t rows, const uint32_t valid, const uint32_t Din,
                        const uint32_t Dout, const uint32_t l2_rounds, const size_t w_offset, const size_t y_offset,
                        const size_t tap_offset, const size_t x_offset = 0) {
    static constexpr npu_tiles IT[8] = {IT0, IT1, IT2, IT3, IT4, IT5, IT6, IT7};
    assert(rows % ROUND_M == 0 && rows > 0 && valid >= 1 && valid <= ROUND_M);
    assert(Din % K_SLICE == 0 && Dout % ROUND_N == 0 && l2_rounds <= Dout / ROUND_N);
    assert(w_offset % 4 == 0 && x_offset % 4 == 0 && y_offset % 2 == 0 && tap_offset % 4 == 0);
    const uint32_t slices = Din / K_SLICE;
    const uint32_t pair_words = 2 * QW_BLOCK_WORDS;
    const uint32_t pair_all_k = slices * pair_words;
    const uint32_t x_row8_words = Din / 8 * TILE_BYTES / 4;
    const uint32_t rounds_m = rows / ROUND_M, rounds_n = Dout / ROUND_N;
    const uint32_t row_words = CONV_TAP_ROW / 4;

    seq->clear_cmds();
    for (int row = 2; row < 6; row++)
        for (uint32_t col = 0; col < 8; col++) {
            seq->rtp_write(get_tile(row, col), K_DIV_K_ADDR, slices);
            seq->rtp_write(get_tile(row, col), K_DIV_K_ADDR + 4, 0);   // the call counter
            seq->rtp_write(get_tile(row, col), ACT_ADDR, 6);
            seq->rtp_write(get_tile(row, col), ACT_ADDR + 4, rounds_m);
            seq->rtp_write(get_tile(row, col), ACT_ADDR + 8, valid);
            seq->rtp_write(get_tile(row, col), ACT_ADDR + 12, l2_rounds);
        }

    uint32_t round = 0;
    for (uint32_t rn = 0; rn < rounds_n; rn++)
        for (uint32_t rm = 0; rm < rounds_m; rm++) {
            const uint32_t bd_offset = (round % 2) * 8;
            const npu_bd_id y_bd = npu_bd_id(0 + bd_offset), x_bd = npu_bd_id(1 + bd_offset), w_bd = npu_bd_id(2 + bd_offset);
            const npu_bd_id t_bd = npu_bd_id(3 + bd_offset);
            for (uint32_t c = 0; c < 8; c++) {
                const uint32_t w_word = (uint32_t)(w_offset / 4) + (16 * rn + 2 * c) * pair_all_k;
                seq->npu_dma_memcpy_nd(4, 2, MM2S, IT[c], w_bd, it_channel_1,
                    {0, 0, 0, w_word}, {slices, 2, 4, pair_words / 4}, {pair_words, pair_all_k, pair_words / 4, 1},
                    -1, 0, false, aggressive_cache);
                const uint32_t a = c / 2, ycol = ROUND_N * rn + 256 * a;
                const uint32_t y_elem = (uint32_t)y_offset + (ROUND_M * rm + 256 * (c % 2)) * Dout + ycol;
                seq->npu_dma_memcpy_nd(2, 0, S2MM, IT[c], y_bd, it_channel_0,
                    {0, 0, 0, y_elem}, {1, 1, 256, 256}, {0, 0, Dout, 1}, -1, 0, true);
            }
            for (uint32_t i = 0; i < 4; i++) {
                const uint32_t x_word = (uint32_t)(x_offset / 4) + (64 * rm + 32 * (i / 2)) * x_row8_words + (i % 2) * (16 * TILE_BYTES / 4);
                seq->npu_dma_memcpy_nd(4, 1, MM2S, IT[2 * i], x_bd, it_channel_0,
                    {0, 0, 0, x_word}, {1, slices, 32, 16 * TILE_BYTES / 4}, {0, 32 * TILE_BYTES / 4, x_row8_words, 1});
            }
            // the taps after the weights on the same channel, one slice of 4 blocks (block r = 4 shifted copies of
            // row r: no zero strides); at most one round's taps queued behind its weights
            if (round > 0)
                for (uint32_t c = 0; c < 8; c++) seq->npu_dma_wait(IT[c], MM2S, it_channel_1);
            for (uint32_t c = 0; c < 8; c++) {
                const uint32_t t_word = (uint32_t)((tap_offset + conv_tap_offset(rn, c, 0)) / 4);
                seq->npu_dma_memcpy_nd(4, 3, MM2S, IT[c], t_bd, it_channel_1,
                    {0, 0, 0, t_word}, {1, 4, 4, row_words}, {0, row_words, 1, 1}, -1, 0, true);
            }
            if (round > 0)
                for (uint32_t c = 0; c < 8; c++) seq->npu_dma_wait(IT[c], S2MM, it_channel_0);
            round++;
        }
    for (uint32_t c = 0; c < 8; c++) seq->npu_dma_wait(IT[c], S2MM, it_channel_0);
    for (uint32_t c = 0; c < 8; c++) seq->npu_dma_wait(IT[c], MM2S, it_channel_1);
    seq->cmds2seq();
}

// ---- vision_mm_acc16.xclbin: the unit's MODEL_TYPE=VISION build (bf16 weights + bias, packed once at load) ----
//   arg 0: y  bf16 [rows][Dout] = act(x . w[n] + bias[n])
//   arg 1: x  bf16 [rows][Din] row major (the cores convert it to bfp16)
//   arg 2: w  pack_w16's layout
// Per 128 output columns p and 256 k slice s, two k halves of W16_HALF_BYTES: the 4 half regions of the cores' w
// (block b = columns 128 p + 32 b ..: [kt 16][n8 4] tiles of 8 weight rows x 8 k, one bfp16 block per row) followed
// by the 128 bf16 biases of the columns.
static constexpr uint32_t W16_HALF_BYTES = 4 * 16 * 4 * TILE_BYTES + 128 * 2;   // 18688
inline size_t w16_bytes(uint32_t Din, uint32_t Dout) { return (size_t)Dout / 128 * (Din / K_SLICE) * 2 * W16_HALF_BYTES; }

/// w(row, k): pointer to the 16 consecutive weights (row, k ..) (k a multiple of 16); bias bf16 [Dout] -> dst of
/// w16_bytes(Din, Dout). Bit-exact with the unit's acc16_pack_w16.
template <typename W>
inline void pack_w16(uint8_t* dst, W&& w, const bf16* bias, uint32_t Din, uint32_t Dout) {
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
                            pack16((const uint16_t*)w(128 * p + 32 * b + 8 * j + r, K_SLICE * s + 128 * kh + 8 * kt),
                                   d, d + 4 * TILE_BYTES);
                        }
            memcpy(h + 4 * 16 * 4 * TILE_BYTES, bias + 128 * p, 128 * sizeof(bf16));
        }
    }
}

/// can the VISION build compute rows x Din -> Dout with act (0 none, 2 tanh GELU, 4 x sigmoid(1.702 x))
inline bool supports_w16(uint32_t rows, uint32_t Din, uint32_t Dout, int act) {
    if (rows % ROUND_M || Din % K_SLICE || !(act == 0 || act == 2 || act == 4)) return false;
    return Dout % ROUND_N == 0 || (Dout % ROUND_N == 512 && Dout >= 3 * 512);
}

/// rows a multiple of 512, Din of 256, Dout of 1024 or of 512 and >= 1536; offsets in bytes (w, x) / elements (y),
/// y_pitch = y row pitch in elements (0: Dout). Rounds as in gen_mm (Dout % 1024 == 512: a leading half round).
inline void gen_mm_w16(npu_sequence* seq, const uint32_t rows, const uint32_t Din, const uint32_t Dout,
                       const size_t w_offset, const size_t y_offset, const int act, const size_t x_offset = 0,
                       uint32_t y_pitch = 0) {
    static constexpr npu_tiles IT[8] = {IT0, IT1, IT2, IT3, IT4, IT5, IT6, IT7};
    const bool half = Dout % ROUND_N == 512;
    assert(supports_w16(rows, Din, Dout, act));
    if (y_pitch == 0) y_pitch = Dout;
    assert(y_pitch >= Dout && y_pitch % 2 == 0);
    assert(w_offset % 4 == 0 && x_offset % 4 == 0 && y_offset % 2 == 0);
    const uint32_t slices = Din / K_SLICE;
    const uint32_t slice_words = 2 * W16_HALF_BYTES / 4;   // 9344 = 16 x 584
    const uint32_t x_row_words = Din / 2;

    seq->clear_cmds();
    for (int row = 2; row < 6; row++)
        for (uint32_t col = 0; col < 8; col++) {
            seq->rtp_write(get_tile(row, col), K_DIV_K_ADDR, slices);
            seq->rtp_write(get_tile(row, col), ACT_ADDR, act);
        }

    uint32_t round = 0;
    auto emit = [&](uint32_t rm, auto group, auto col) {
        const uint32_t bd_offset = (round % 2) * 8;
        const npu_bd_id y_bd = npu_bd_id(0 + bd_offset), x_bd = npu_bd_id(1 + bd_offset), w_bd = npu_bd_id(2 + bd_offset);
        for (uint32_t c = 0; c < 8; c++) {
            const uint32_t w_word = (uint32_t)(w_offset / 4) + group(c) * slices * slice_words;
            seq->npu_dma_memcpy_nd(4, 2, MM2S, IT[c], w_bd, it_channel_1,
                {0, 0, 0, w_word}, {1, slices, 16, slice_words / 16}, {0, slice_words, slice_words / 16, 1},
                -1, 0, false, aggressive_cache);
            const uint32_t y_elem = (uint32_t)y_offset + (ROUND_M * rm + 128 * (c % 4)) * y_pitch + col(c);
            seq->npu_dma_memcpy_nd(2, 0, S2MM, IT[c], y_bd, it_channel_0,
                {0, 0, 0, y_elem}, {1, 1, 128, 512}, {0, 0, y_pitch, 1}, -1, 0, true);
        }
        for (uint32_t i = 0; i < 4; i++) {
            // core row i: per k slice its 128 rows x 256 k
            const uint32_t x_word = (uint32_t)(x_offset / 4) + (ROUND_M * rm + 128 * i) * x_row_words;
            seq->npu_dma_memcpy_nd(4, 1, MM2S, IT[2 * i], x_bd, it_channel_0,
                {0, 0, 0, x_word}, {1, slices, 128, K_SLICE / 2}, {0, K_SLICE / 2, x_row_words, 1});
        }
        if (round > 0)
            for (uint32_t c = 0; c < 8; c++) seq->npu_dma_wait(IT[c], S2MM, it_channel_0);
        round++;
    };

    const uint32_t rounds_m = rows / ROUND_M, rounds_n = Dout / ROUND_N;
    const uint32_t col0 = half ? 512 : 0, group0 = half ? 4 : 0;
    for (uint32_t rm = 0; rm < rounds_m; rm++) {
        if (half) emit(rm, [](uint32_t c) { return c % 4; }, [](uint32_t c) { return c < 4 ? 0u : 1024u; });
        for (uint32_t rn = 0; rn < rounds_n; rn++)
            emit(rm, [&](uint32_t c) { return group0 + 8 * rn + c; }, [&](uint32_t c) { return col0 + ROUND_N * rn + 512 * (c / 4); });
    }
    for (uint32_t c = 0; c < 8; c++) seq->npu_dma_wait(IT[c], S2MM, it_channel_0);
    seq->cmds2seq();
}

}  // namespace qwen3_5vl_acc16
