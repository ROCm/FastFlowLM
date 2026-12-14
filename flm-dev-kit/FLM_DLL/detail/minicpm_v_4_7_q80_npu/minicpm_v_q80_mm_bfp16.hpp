// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file minicpm_v_q80_mm_bfp16.hpp
/// \brief The prefill projections on mm_bfp16.xclbin (FLM_Xclbin/MiniCPM_V_BF16/bfp16_mm): Y = X W^T, both operands bfp16
///        (8 values share one exponent), fp32 sums, bf16 out.
///
/// The namespace below is a copy of the unit's host/seq_gen.hpp and host/pack_bfp16.hpp (engines do not share headers with
/// inline functions); keep it in sync with the kernel. The weights are packed once at load (one BO per layer, the calls of
/// the layer back to back); X is packed per call, round to nearest even. A call takes at most 31 rounds of 256 rows
/// (stream mode: 256 / KC rounds); longer inputs are split over calls.
#ifndef __MINICPM_V_Q80_MM_BFP16_HPP__
#define __MINICPM_V_Q80_MM_BFP16_HPP__
#pragma once
#include <cassert>
#include <cstdio>
#include <cmath>
#include <cstring>
#include <map>
#include <memory>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "minicpm_v_q80_nan_trace.hpp"
#include "minicpm_v_q80_profile.hpp"
#include <immintrin.h>
#include <omp.h>
#include "npu_utils/npu_utils.hpp"
#include "tensor_utils/q4_npu_eXpress.hpp"
#include "minicpm_v_q80_model_def.hpp"
#include "cpu_functions.hpp"
#include "image/npu/vision_bo.hpp"
#include "minicpm_v_q80_pf_overlay_ctl.hpp"

namespace mcv_q80_mm {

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
    uint32_t rtp_addr = CT_RTP_ADDR;   //!< prefill_overlay.xclbin: mcv_q80_pf_overlay::MM_RTP_ADDR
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
            seq->rtp_write(t, c.rtp_addr, KC);
            seq->rtp_write(t, c.rtp_addr + 4, R * c.nb);
            seq->rtp_write(t, c.rtp_addr + 8, c.act);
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
    #pragma omp parallel for num_threads(mcv_q80_host_team_threads()) schedule(static)
    for (int n = 0; n < (int)N; n++) {
        for (uint32_t k8 = 0; k8 < K / 8; k8++) encode_block(dst + w_block_offset(n, k8, KC), w + (size_t)n * K + 8 * k8);
        const uint32_t nb = n / 1024, col = (n / 128) % 8, h = (n / 64) % 2;
        for (uint32_t kc = 0; kc < KC; kc++) {
            uint8_t* chunk = dst + ((((size_t)nb * 8 + col) * KC + kc) * 2 + h) * half_bytes;
            std::memset(chunk + 9216 + 2 * (n % 64), 0, 2);
        }
    }
}

}  // namespace mcv_q80_mm

/// The prefill projections of one model on mm_bfp16.xclbin: packed weights per layer, packed X scratch, cached call apps.
struct minicpm_v_q80_mm_bfp16 {
    enum proj_t { LIN_QKV = 0, LIN_Z, LIN_O, ATT_Q, ATT_G, ATT_KV, ATT_O, UPGATE, DOWN, PROJ_COUNT };
    /// packed X scratch, one per input kind: input norm (K = D), post-attention norm (K = D), after_mix / gated attention (2048), hid
    enum xslot_t { X_IN = 0, X_MLP, X_MIX, X_HID, XSLOT_COUNT };
    struct proj_info { uint32_t N = 0, K = 0; size_t w_off = 0; xslot_t slot = X_IN; const char* name = ""; };

    proj_info proj[PROJ_COUNT];
    size_t linear_bytes = 0, attn_bytes = 0;
    npu_app_manager* mgr = nullptr;
    npu_xclbin_manager* npu = nullptr;
    buffer<u8> xb[XSLOT_COUNT];
    size_t xb_rows[XSLOT_COUNT] = {0, 0, 0, 0};
    std::vector<buffer<u8>> retired_xb;   //!< X buffers replaced during a prefill, kept until the next reserve_x()
    bool x_reserved = false;              //!< reserve_x() has run, so pack_x should never have to grow a slot
    std::map<std::tuple<int, uint32_t, uint32_t, size_t, uint32_t>, std::unique_ptr<npu_app>> apps;
    int layer = -1;   //!< for the debug lines
    /// FLM_MINICPM_V_PREFILL_V2 >= 6: mgr is prefill_overlay.xclbin's; every call sequence starts with the dispatcher words
    mcv_q80_npu::prefill_overlay_ctl* ovl = nullptr;

    using run_t = decltype(std::declval<npu_app&>().create_run(std::declval<buffer<bf16>&>(), std::declval<buffer<u8>&>(), std::declval<buffer<u8>&>()));
    /// the calls of one projection over rows [r0, r0 + n), started and not yet waited for
    struct pending_t {
        std::vector<run_t> runs;
        std::vector<npu_app*> apps;   //!< the app of each run (an overlay run that failed is run again)
        int p = -1, r0 = 0, n = 0;
        buffer<bf16>* y = nullptr;
        buffer<u8>* w = nullptr;
        size_t y_base = 0;
        uint32_t ldy = 0;
    };

    void init(npu_xclbin_manager* npu_, npu_app_manager* mgr_, const minicpm_v_q80_desc& d) {
        npu = npu_;
        mgr = mgr_;
        const uint32_t D = d.D, IS = d.intermediate_size;
        auto set = [&](proj_t p, uint32_t N, uint32_t K, xslot_t s, const char* name, size_t& off) {
            if (N % 1024 || K % 128 || (K / 128 > mcv_q80_mm::KC_SINGLE && K % 512))
                throw std::runtime_error(std::string("minicpm_v_4_7_q80_npu: bfp16 mm cannot take ") + name + " (" + std::to_string(N) + " x " + std::to_string(K) + ")");
            proj[p] = {N, K, off, s, name};
            off += mcv_q80_mm::w_bytes(N, K);
        };
        size_t lin = 0, att = 0;
        set(UPGATE, 2 * IS, D, X_MLP, "upgate", lin);
        set(DOWN, D, IS, X_HID, "down", lin);
        att = lin;
        set(LIN_QKV, d.Linear_DQKV, D, X_IN, "linear_qkv", lin);
        set(LIN_Z, d.Linear_DV, D, X_IN, "linear_z", lin);
        set(LIN_O, D, d.Linear_DV, X_MIX, "linear_o", lin);
        set(ATT_Q, d.DQ, D, X_IN, "attn_q", att);
        set(ATT_G, d.DQ, D, X_IN, "attn_gate", att);
        set(ATT_KV, d.DK + d.DV, D, X_IN, "attn_kv", att);
        set(ATT_O, D, d.DQ, X_MIX, "attn_o", att);
        linear_bytes = lin;
        attn_bytes = att;
    }

    size_t layer_bytes(bool is_attn) const { return is_attn ? attn_bytes : linear_bytes; }

    /// one layer's packed weights from the Q8_0 tensors of model.q4nx, dequantized to row-major bf16 first, so prefill
    /// reads the weights decode reads (bf16(q * d), K = the descriptor's shape[0])
    void pack_layer(minicpm_v_q80_desc& d, int layer_idx, Q4NX& q4nx, buffer<u8>& dst) {
        const bool is_attn = d.is_attn_layer(layer_idx);
        u8* base = dst.data();
        auto load = [&](weight_desc_t& wd) {
            buffer<u8> w;
            q4nx.load_weights(w, wd.format_name(layer_idx));
            return minicpm_v_q80_desc::dequant_q80_to_bf16(w, (int)wd.shape[0]);
        };
        auto pack = [&](proj_t p, const u8* rows) {
            mcv_q80_mm::pack_w(base + proj[p].w_off, reinterpret_cast<const uint16_t*>(rows), proj[p].N, proj[p].K);
        };
        auto& any_layer = static_cast<minicpm_v_q80_layer_weright_def&>(*d.weight_desc[is_attn ? d.attn_idx : d.lin_idx]);
        {
            const uint32_t IS = d.intermediate_size, D = d.D, slab = 512;
            buffer<u8> up = load(any_layer.ffn_up), gate = load(any_layer.ffn_gate);
            std::vector<u8> ug((size_t)2 * IS * D * sizeof(bf16));
            const size_t slab_bytes = (size_t)slab * D * sizeof(bf16);
            for (uint32_t s = 0; s < IS / slab; s++) {
                std::memcpy(ug.data() + (2 * s) * slab_bytes, up.data() + s * slab_bytes, slab_bytes);
                std::memcpy(ug.data() + (2 * s + 1) * slab_bytes, gate.data() + s * slab_bytes, slab_bytes);
            }
            pack(UPGATE, ug.data());
            pack(DOWN, load(any_layer.ffn_down).data());
        }
        if (is_attn) {
            auto& a = static_cast<minicpm_v_q80_attn_layer&>(any_layer);
            buffer<u8> qg = load(a.attn_q);
            pack(ATT_Q, qg.data());
            pack(ATT_G, qg.data() + qg.size() / 2);
            buffer<u8> k = load(a.attn_k), v = load(a.attn_v);
            std::vector<u8> kv(k.size() + v.size());
            std::memcpy(kv.data(), k.data(), k.size());
            std::memcpy(kv.data() + k.size(), v.data(), v.size());
            pack(ATT_KV, kv.data());
            pack(ATT_O, load(a.attn_output).data());
        } else {
            auto& l = static_cast<minicpm_v_q80_linear_layer&>(any_layer);
            pack(LIN_QKV, load(l.linear_attn_qkv).data());
            pack(LIN_Z, load(l.attn_gate).data());
            pack(LIN_O, load(l.ssm_out).data());
        }
        dst.sync_to_device();
    }

    static uint32_t rounds_of(int rows) { return (uint32_t)((rows + 255) / 256); }

    /// Sizes every X slot for an L-row prefill before its first run starts. A started run reads its slot's buffer
    /// until it is waited for, and the pipelined linear layer starts the runs of one row group before it packs the
    /// next, so a slot replaced mid-prefill would be freed while still being read. Call with no run in flight.
    void reserve_x(int L) {
        retired_xb.clear();
        const int end = (int)rounds_of(L) * 256;
        for (int s = 0; s < XSLOT_COUNT; s++) {
            uint32_t K = 0;
            for (int p = 0; p < PROJ_COUNT; p++) {
                if (proj[p].slot == s && proj[p].K > K) K = proj[p].K;
            }
            if (K > 0) _grow_x((xslot_t)s, end, K, -1);
        }
        x_reserved = true;
    }

    /// slot s holds at least `end` rows of K afterwards; a replaced buffer is kept in retired_xb, not freed
    void _grow_x(xslot_t s, int end, uint32_t K, int r0) {
        if (xb_rows[s] >= (size_t)end) return;
        const size_t rows = (size_t)(end + 511) / 512 * 512;
        if (mcv_q80_nan::level()) {
            std::fprintf(stderr, "[NAN_TRACE] mm X slot %d grows %zu -> %zu rows at r0 %d%s\n", (int)s, xb_rows[s], rows, r0,
                         r0 < 0 ? " (reserve, no run in flight)" : " (runs started earlier may still read the old buffer)");
        }
        if (r0 >= 0 && x_reserved) {
            std::fprintf(stderr, "[WARNING] minicpm_v bfp16 mm: X slot %d grew inside a prefill (%zu -> %zu rows); "
                                 "the old buffer is kept alive until the next prefill\n", (int)s, xb_rows[s], rows);
        }
        if (xb_rows[s] > 0) retired_xb.push_back(std::move(xb[s]));
        xb[s] = npu->create_bo_buffer<u8>(mcv_q80_mm::x_bytes((uint32_t)rows, K));
        xb_rows[s] = rows;
    }

    /// rows [r0, r0 + n) of src (bf16, row pitch ld) into slot s, rows up to the next 256 boundary zero. r0 % 256 == 0.
    void pack_x(xslot_t s, const bf16* src, int ld, int r0, int n, uint32_t K) {
        uint8_t* dst = x_open(s, r0, n, K);
        const int end = x_end(r0, n);
        const int blocks = (end - r0) / 16;
        #pragma omp parallel for num_threads(mcv_q80_host_team_threads()) schedule(static)
        for (int b = 0; b < blocks; b++) {
            const int rb0 = r0 + 16 * b;
            for (int i = 0; i < 16; i++) {
                const int r = rb0 + i;
                if (r < r0 + n) x_row(dst, r, K, src + (size_t)r * ld);
                else x_zero(dst, r, K);
            }
        }
        x_close(s, r0, n, K);
    }

    /// The pieces of pack_x for a host pass that makes its rows itself: x_open, then x_row for every row of [r0, r0 + n)
    /// and x_zero for every row of [r0 + n, x_end), then x_close. Same bytes as pack_x of the same rows.
    static int x_end(int r0, int n) { return (int)rounds_of(r0 + n) * 256; }
    uint8_t* x_open(xslot_t s, int r0, int n, uint32_t K) {
        assert(r0 % 256 == 0);
        _grow_x(s, x_end(r0, n), K, r0);
        return xb[s].data();
    }
    static void x_row(uint8_t* dst, int r, uint32_t K, const bf16* src) {
        const uint32_t KC = K / 128;
        const uint16_t* row = reinterpret_cast<const uint16_t*>(src);
        for (uint32_t k8 = 0; k8 < K / 8; k8 += 2)
            mcv_q80_mm::encode2(dst + mcv_q80_mm::x_block_offset(r, k8, KC), dst + mcv_q80_mm::x_block_offset(r, k8 + 1, KC), row + 8 * k8);
    }
    static void x_zero(uint8_t* dst, int r, uint32_t K) {
        const uint32_t KC = K / 128;
        for (uint32_t k8 = 0; k8 < K / 8; k8++) std::memset(dst + mcv_q80_mm::x_block_offset(r, k8, KC), 0, 9);
    }
    void x_close(xslot_t s, int r0, int n, uint32_t K) {
        const int end = x_end(r0, n);
        const size_t row_bytes = mcv_q80_mm::x_bytes(16, K) / 16;
        const auto t_sync = mcv_q80_prof::fine() ? mcv_q80_prof::clock::now() : mcv_q80_prof::clock::time_point{};
        mcv_q80_npu::sync_to_device_range(xb[s], (size_t)r0 * row_bytes, (size_t)(end - r0) * row_bytes);
        if (mcv_q80_prof::fine()) mcv_q80_prof::pf_add("sub:xsync", mcv_q80_prof::ms_between(t_sync, mcv_q80_prof::clock::now()));
    }

    /// A pass that packed rows [0, L) of slot s for a later stage marks them here; that stage's take_packed() then skips its own pack_x
    int x_packed[XSLOT_COUNT] = {-1, -1, -1, -1};
    void mark_packed(xslot_t s, int L) { x_packed[s] = L; }
    bool take_packed(xslot_t s, int L) {
        const bool hit = x_packed[s] == L;
        x_packed[s] = -1;
        return hit;
    }

    /// FLM_MCV_PF_DEVTIME=1 (with FLM_MINICPM_V_PROFILE=2, diagnostic only): start() waits for its runs at once and adds
    /// start -> done under dev:<projection>, so the array time of each projection is seen alone (no overlap with the host)
    static bool devtime() {
        static const bool v = [] { const char* e = std::getenv("FLM_MCV_PF_DEVTIME"); return e != nullptr && std::atoi(e) == 1; }();
        return v && mcv_q80_prof::fine();
    }

    npu_app& app_for(int p, uint32_t R, uint32_t round0, size_t y_base, uint32_t ldy) {
        const auto key = std::make_tuple(p, R, round0, y_base, ldy);
        auto it = apps.find(key);
        if (it != apps.end()) return *it->second;
        const proj_info& pi = proj[p];
        const uint32_t KC = pi.K / 128;
        mcv_q80_mm::call_t c{R, KC, pi.N / 1024, ldy, 0};
        c.x_words = (size_t)round0 * 256 / 16 * KC * mcv_q80_mm::X_BLOCK_WORDS;
        c.w_words = pi.w_off / 4;
        c.y_elems = y_base + (size_t)round0 * 256 * ldy;
        if (ovl) c.rtp_addr = mcv_q80_pf_overlay::MM_RTP_ADDR;
        auto app = std::make_unique<npu_app>(mgr->create_app());
        mcv_q80_mm::gen_gemm(app->seq(), c);
        if (ovl) {
            // one gemm call per core per call sequence
            npu_sequence go(device_npu2);
            go.clear_cmds();
            mcv_q80_pf_overlay::gen_go(go, mcv_q80_pf_overlay::OP_MM, 1);
            mcv_q80_pf_overlay::join(*app->seq(), &go, nullptr);
        }
        return *apps.emplace(key, std::move(app)).first->second;
    }

    /// the projection p of the packed rows [r0, r0 + n) of its slot: y rows y_base / ldy + r0 .. (pitch ldy) of y; started, not waited for
    pending_t start(proj_t p, buffer<u8>& w, buffer<bf16>& y, size_t y_base, uint32_t ldy, int r0, int n) {
        const proj_info& pi = proj[p];
        const uint32_t KC = pi.K / 128;
        const bool stream = KC > mcv_q80_mm::KC_SINGLE;
        const uint32_t cap = stream ? std::min(mcv_q80_mm::MAX_ROUNDS, mcv_q80_mm::MAX_QUEUE_REPEAT / KC) : mcv_q80_mm::MAX_ROUNDS;
        const uint32_t first = (uint32_t)r0 / 256, total = rounds_of(r0 + n) - first;
        const uint32_t calls = (total + cap - 1) / cap;
        pending_t pend;
        pend.p = p; pend.r0 = r0; pend.n = n; pend.y = &y; pend.w = &w; pend.y_base = y_base; pend.ldy = ldy;
        uint32_t done = 0;
        if (ovl) ovl->ensure_mm();
        const auto t_dev = devtime() ? mcv_q80_prof::clock::now() : mcv_q80_prof::clock::time_point{};
        for (uint32_t c = 0; c < calls; c++) {
            const uint32_t R = (total - done + (calls - c) - 1) / (calls - c);
            npu_app& app = app_for(p, R, first + done, y_base, ldy);
            pend.apps.push_back(&app);
            pend.runs.emplace_back(app.create_run(y, xb[pi.slot], w));
            pend.runs.back().start();
            done += R;
        }
        if (devtime()) {
            if (ovl) {
                _wait_ovl(pend, "devtime");
            } else {
                for (auto& r : pend.runs) flm::npu::wait_for_completion(r, "minicpm-v bfp16 mm devtime");
            }
            mcv_q80_prof::pf_add((std::string("dev:") + pi.name).c_str(), mcv_q80_prof::ms_between(t_dev, mcv_q80_prof::clock::now()));
        }
        return pend;
    }

    void wait(pending_t& pend, const char* where) {
        if (ovl) {
            _wait_ovl(pend, where);
        } else {
            for (auto& r : pend.runs) flm::npu::wait_for_completion(r, std::string("minicpm-v bfp16 mm ") + proj[pend.p].name + " " + where);
        }
        pend.runs.clear();
        pend.apps.clear();
#ifdef ENABLE_DEBUG
        check_exact(pend);
#endif
    }

    /// overlay: wait for every run; from the first one that did not complete on, run them again (in order, each its own
    /// submission) after a full switch. Afterwards every run in `pend` has completed, or this throws.
    void _wait_ovl(pending_t& pend, const char* where) {
        size_t bad = pend.runs.size();
        ert_cmd_state st = ERT_CMD_STATE_COMPLETED;
        for (size_t i = 0; i < pend.runs.size(); i++) {
            const ert_cmd_state si = pend.runs[i].wait();
            if (si != ERT_CMD_STATE_COMPLETED && bad == pend.runs.size()) { bad = i; st = si; }
        }
        if (bad == pend.runs.size()) return;
        const proj_info& pi = proj[pend.p];
        auto again = [&] {
            for (size_t i = bad; i < pend.runs.size(); i++) {
                pend.runs[i] = pend.apps[i]->create_run(*pend.y, xb[pi.slot], *pend.w);
                pend.runs[i].start();
                const ert_cmd_state si = pend.runs[i].wait();
                if (si != ERT_CMD_STATE_COMPLETED) return si;
            }
            return ERT_CMD_STATE_COMPLETED;
        };
        st = ovl->recover(std::string("mm ") + pi.name + " " + where, st, again);
        if (st != ERT_CMD_STATE_COMPLETED)
            throw std::runtime_error(std::string("minicpm-v bfp16 mm ") + pi.name + " " + where + " on the prefill overlay ended with state " + std::to_string((int)st));
    }

    void run(proj_t p, buffer<u8>& w, buffer<bf16>& y, size_t y_base, uint32_t ldy, int r0, int n, const char* where) {
        pending_t pend = start(p, w, y, y_base, ldy, r0, n);
        wait(pend, where);
    }

#ifdef ENABLE_DEBUG
    /// FLM_MCV_MM_EXACT=<rows>: the call again on the host from the packed operands (fp32 sum in k order, bf16 RNE, as the unit's
    /// test) for <rows> rows spread over [r0, r0 + n); prints the bit-exact share and the largest difference
    void check_exact(const pending_t& pend) {
        static const int want = [] { const char* e = std::getenv("FLM_MCV_MM_EXACT"); return e ? std::atoi(e) : 0; }();
        if (want <= 0 || pend.n <= 0) return;
        const proj_info& pi = proj[pend.p];
        const uint32_t K = pi.K, KC = K / 128, N = pi.N;
        const int rows = std::min(want, pend.n);
        std::vector<int> pick(rows);
        for (int i = 0; i < rows; i++) pick[i] = pend.r0 + (int)((long long)i * pend.n / rows);
        const uint8_t* xp = xb[pi.slot].data();
        const uint8_t* wp = pend.w->data() + pi.w_off;
        std::vector<float> wd((size_t)N * K);
        #pragma omp parallel for schedule(static)
        for (int n = 0; n < (int)N; n++)
            for (uint32_t k8 = 0; k8 < K / 8; k8++)
                for (int i = 0; i < 8; i++) wd[(size_t)n * K + 8 * k8 + i] = mcv_q80_mm::block_value(wp + mcv_q80_mm::w_block_offset(n, k8, KC), i);
        size_t exact = 0, total = 0, one_ulp = 0;
        double max_abs = 0;
        for (int r : pick) {
            mcv_q80_npu::sync_from_device_range(*pend.y, pend.y_base + (size_t)r * pend.ldy, N);
            std::vector<float> xd(K);
            for (uint32_t k8 = 0; k8 < K / 8; k8++)
                for (int i = 0; i < 8; i++) xd[8 * k8 + i] = mcv_q80_mm::block_value(xp + mcv_q80_mm::x_block_offset(r, k8, KC), i);
            const uint16_t* got = reinterpret_cast<const uint16_t*>(pend.y->data() + pend.y_base + (size_t)r * pend.ldy);
            std::vector<uint16_t> ref(N);
            #pragma omp parallel for schedule(static)
            for (int n = 0; n < (int)N; n++) {
                float acc = 0;
                const float* b = &wd[(size_t)n * K];
                for (uint32_t k = 0; k < K; k++) acc += xd[k] * b[k];
                uint32_t u; std::memcpy(&u, &acc, 4);
                ref[n] = (uint16_t)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
            }
            for (uint32_t n = 0; n < N; n++) {
                const uint32_t gu = (uint32_t)got[n] << 16, ru = (uint32_t)ref[n] << 16;
                float gf, rf; std::memcpy(&gf, &gu, 4); std::memcpy(&rf, &ru, 4);
                total++;
                if (got[n] == ref[n]) exact++;
                else if (std::abs((int)got[n] - (int)ref[n]) == 1) one_ulp++;
                max_abs = std::max(max_abs, (double)std::fabs(gf - rf));
            }
        }
        std::printf("[mm_exact] layer %d %-11s rows %d/%d N %u K %u: bit-exact %.4f%% (%zu/%zu), 1-ulp %zu, max abs %.3e\n", layer,
                    pi.name, rows, pend.n, N, K, 100.0 * exact / std::max<size_t>(total, 1), exact, total, one_ulp, max_abs);
        std::fflush(stdout);
    }
#endif
};

#endif
