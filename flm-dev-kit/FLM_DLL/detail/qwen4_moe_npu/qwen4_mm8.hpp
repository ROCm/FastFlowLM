// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.
#pragma once
/// \file qwen4_mm8.hpp
/// \brief Self-contained host driver for Qwen4's general 8-token Q4_K NPU GEMM (`q4k_mm8.xclbin`).
///
/// Computes Y[0..T-1, 0..M-1] = X[0..T-1, 0..K-1] @ W^T for 1 <= T <= 8 tokens in ONE pass over W,
/// reading directly from Qwen4's existing `reorder_cpy(..., flm_q4k, vertical_blocks=2)` /
/// `reorder_cpy_lm_head(..., flm_q4k, vertical_blocks=4)` BOs with ZERO extra weight RAM.
/// Supports ANY M multiple of 1024 (dense proj, shared expert, lm_head) and ANY K multiple of 256
/// (K <= 2048 in one dispatch; K = 4096 split into two contiguous 2048-col passes).

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <immintrin.h>
#include <stdexcept>
#include <unordered_map>
#include <vector>

#include "npu_utils/npu_utils.hpp"

namespace qwen4_mm8 {

static constexpr int MAX_TOK = 8;
static constexpr int MAX_D = 2048;
static constexpr int MAX_KB = MAX_D / 256;          // 8
static constexpr int COLS = 8;
static constexpr int M_PER_ROUND = 1024;            // 8 cols * 4 cores * 32 rows
static constexpr size_t Q4K_BLK_BYTES = 4736;
static constexpr int X_PKT_ID = 0;
static constexpr int W_PKT_ID = 1;
static constexpr int NO_PKT = -1;
static constexpr int LOOKAHEAD = 3;
static constexpr size_t HDR_BYTES = 64;
static constexpr size_t XT_BYTES = static_cast<size_t>(MAX_D / 8) * 72;   // 18432
static constexpr size_t XST_BYTES = static_cast<size_t>(MAX_KB) * 72;     // 576
static constexpr size_t X_BO_BYTES = ((HDR_BYTES + 2 * XT_BYTES + 2 * XST_BYTES) + 63) / 64 * 64;  // 38080

static constexpr npu_tiles IT[COLS] = {IT0, IT1, IT2, IT3, IT4, IT5, IT6, IT7};

namespace detail {

static inline float bf2f(uint16_t v) {
    uint32_t u = static_cast<uint32_t>(v) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

static inline uint16_t f2bf(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

static inline void bfp_enc8(uint8_t* out, const uint16_t* v) {
    int ex[8], mx = 0;
    for (int i = 0; i < 8; ++i) {
        ex[i] = (v[i] >> 7) & 0xFF;
        if (ex[i] > mx) mx = ex[i];
    }
    out[0] = static_cast<uint8_t>(mx);
    for (int i = 0; i < 8; ++i) {
        int32_t mag = static_cast<int32_t>((static_cast<uint32_t>(v[i]) & 0x7Fu) << 16);
        if (ex[i]) mag |= 0x800000;
        const int32_t sg = (v[i] & 0x8000u) ? -mag : mag;
        int sh = 17 + mx - ex[i];
        if (sh > 31) sh = 31;
        int32_t q = sg >> sh;
        const int32_t rem = sg - static_cast<int32_t>(static_cast<uint32_t>(q) << sh);
        const int32_t half = 1 << (sh - 1);
        if (rem > half || (rem == half && (q & 1))) ++q;
        if (q > 127) q = 127;
        out[1 + i] = static_cast<uint8_t>(static_cast<int8_t>(q));
    }
}

static inline void bfp_dec8(float* d, const uint8_t* b) {
    for (int i = 0; i < 8; ++i) {
        d[i] = static_cast<float>(std::ldexp(static_cast<double>(static_cast<int8_t>(b[1 + i])), static_cast<int>(b[0]) - 133));
    }
}

static inline void bfp_pair8(uint8_t* hi, uint8_t* lo, const double* v, double* d) {
    uint16_t b[8];
    float dh[8], dl[8];
    for (int i = 0; i < 8; ++i) b[i] = f2bf(static_cast<float>(v[i]));
    bfp_enc8(hi, b);
    bfp_dec8(dh, hi);
    for (int i = 0; i < 8; ++i) b[i] = f2bf(static_cast<float>(v[i] - dh[i]));
    bfp_enc8(lo, b);
    bfp_dec8(dl, lo);
    for (int i = 0; i < 8; ++i) d[i] = static_cast<double>(dh[i]) + dl[i];
}

#if defined(__AVX512F__)
static inline __m512i bfp_enc16(__m512i b, __m512i* mx_out) {
    const __m512i ex = _mm512_and_si512(_mm512_srli_epi32(b, 7), _mm512_set1_epi32(0xFF));
    __m512i mx = _mm512_max_epi32(ex, _mm512_shuffle_epi32(ex, _MM_PERM_CDAB));
    mx = _mm512_max_epi32(mx, _mm512_shuffle_epi32(mx, _MM_PERM_BADC));
    mx = _mm512_max_epi32(mx, _mm512_shuffle_i32x4(mx, mx, _MM_SHUFFLE(2, 3, 0, 1)));
    __m512i mag = _mm512_slli_epi32(_mm512_and_si512(b, _mm512_set1_epi32(0x7F)), 16);
    mag = _mm512_mask_or_epi32(mag, _mm512_test_epi32_mask(ex, ex), mag, _mm512_set1_epi32(0x800000));
    const __mmask16 neg = _mm512_test_epi32_mask(b, _mm512_set1_epi32(0x8000));
    const __m512i sg = _mm512_mask_sub_epi32(mag, neg, _mm512_setzero_si512(), mag);
    const __m512i sh = _mm512_min_epi32(_mm512_sub_epi32(_mm512_add_epi32(mx, _mm512_set1_epi32(17)), ex), _mm512_set1_epi32(31));
    __m512i q = _mm512_srav_epi32(sg, sh);
    const __m512i rem = _mm512_sub_epi32(sg, _mm512_sllv_epi32(q, sh));
    const __m512i half = _mm512_sllv_epi32(_mm512_set1_epi32(1), _mm512_sub_epi32(sh, _mm512_set1_epi32(1)));
    const __mmask16 up = _mm512_cmpgt_epi32_mask(rem, half) |
                         (_mm512_cmpeq_epi32_mask(rem, half) & _mm512_test_epi32_mask(q, _mm512_set1_epi32(1)));
    q = _mm512_mask_add_epi32(q, up, q, _mm512_set1_epi32(1));
    *mx_out = mx;
    return _mm512_min_epi32(q, _mm512_set1_epi32(127));
}

static inline __m512i f2bf16(__m512 f) {
    const __m512i u = _mm512_castps_si512(f);
    return _mm512_srli_epi32(
        _mm512_add_epi32(_mm512_add_epi32(u, _mm512_set1_epi32(0x7FFF)),
                         _mm512_and_si512(_mm512_srli_epi32(u, 16), _mm512_set1_epi32(1))),
        16);
}

static inline __m512 bfp_dec16(__m512i q, __m512i mx) {
    return _mm512_scalef_ps(_mm512_cvtepi32_ps(q), _mm512_cvtepi32_ps(_mm512_sub_epi32(mx, _mm512_set1_epi32(133))));
}

static inline void put9x2(uint8_t* o, __m512i q, __m512i mx) {
    alignas(64) int32_t qa[16], ma[16];
    _mm512_store_si512(reinterpret_cast<__m512i*>(qa), q);
    _mm512_store_si512(reinterpret_cast<__m512i*>(ma), mx);
    o[0] = static_cast<uint8_t>(ma[0]);
    o[9] = static_cast<uint8_t>(ma[8]);
    for (int i = 0; i < 8; ++i) {
        o[1 + i] = static_cast<uint8_t>(static_cast<int8_t>(qa[i]));
        o[10 + i] = static_cast<uint8_t>(static_cast<int8_t>(qa[8 + i]));
    }
}
#endif

}  // namespace detail

/// Reusable runner for `q4k_mm8.xclbin` (general 8-token Q4_K GEMM with dynamic rounds & k_blocks).
class Q4kMM8Runner {
public:
    Q4kMM8Runner() = default;

    void init(npu_app_manager* mgr, int max_rounds = 243) {
        mgr_ = mgr;
        app_ = mgr_->create_app();
        max_rounds_ = max_rounds;
        x_bo_ = app_.create_bo_buffer<uint8_t>(X_BO_BYTES);
        y_bo_ = app_.create_bo_buffer<uint16_t>(static_cast<size_t>(max_rounds_) * 8192);
        std::memset(x_bo_.data(), 0, x_bo_.size());
        std::memset(y_bo_.data(), 0, y_bo_.size() * sizeof(uint16_t));
        x_bo_.sync_to_device();
        y_bo_.sync_to_device();
        ready_ = true;
    }

    bool ready() const { return ready_; }

    /// Pack X[0..T-1, k_offset .. k_offset + k_sub - 1] into x_bo_ with header (rounds, k_blocks).
    /// `X` has row stride `ldx` (in floats). `k_sub` must be a multiple of 256 and <= 2048.
    void pack_x_f32(const float* X, int T, int ldx, int k_offset, int k_sub, int rounds) {
        const int kb = k_sub / 256;
        uint8_t* xb = x_bo_.data();
        std::memset(xb, 0, HDR_BYTES);
        uint32_t* hdr = reinterpret_cast<uint32_t*>(xb);
        hdr[0] = static_cast<uint32_t>(rounds);
        hdr[1] = static_cast<uint32_t>(kb);

        uint8_t* xd = xb + HDR_BYTES;
        static thread_local std::vector<float> xf;
        static thread_local std::vector<double> xe;
        xf.assign(static_cast<size_t>(MAX_TOK) * k_sub, 0.0f);
        xe.assign(static_cast<size_t>(MAX_TOK) * k_sub, 0.0);

        for (int t = 0; t < T; ++t) {
            const float* src = X + static_cast<size_t>(t) * ldx + k_offset;
            float* dst = xf.data() + static_cast<size_t>(t) * k_sub;
            std::memcpy(dst, src, static_cast<size_t>(k_sub) * sizeof(float));
        }

#if defined(__AVX512F__)
        const int n_kt = k_sub / 8;
        for (int kt = 0; kt < n_kt; ++kt) {
            for (int t = 0; t < MAX_TOK; t += 2) {
                const float* v0 = xf.data() + static_cast<size_t>(t) * k_sub + 8 * kt;
                const float* v1 = v0 + k_sub;
                const __m512 v = _mm512_insertf32x8(_mm512_castps256_ps512(_mm256_loadu_ps(v0)), _mm256_loadu_ps(v1), 1);
                __m512i mh, ml;
                const __m512i qh = detail::bfp_enc16(detail::f2bf16(v), &mh);
                const __m512 dh = detail::bfp_dec16(qh, mh);
                const __m512i ql = detail::bfp_enc16(detail::f2bf16(_mm512_sub_ps(v, dh)), &ml);
                const __m512 dl = detail::bfp_dec16(ql, ml);
                detail::put9x2(xd + static_cast<size_t>(kt) * 72 + t * 9, qh, mh);
                detail::put9x2(xd + XT_BYTES + static_cast<size_t>(kt) * 72 + t * 9, ql, ml);
                double* e0 = xe.data() + static_cast<size_t>(t) * k_sub + 8 * kt;
                _mm512_storeu_pd(e0, _mm512_add_pd(_mm512_cvtps_pd(_mm512_castps512_ps256(dh)),
                                                   _mm512_cvtps_pd(_mm512_castps512_ps256(dl))));
                _mm512_storeu_pd(e0 + k_sub, _mm512_add_pd(_mm512_cvtps_pd(_mm512_extractf32x8_ps(dh, 1)),
                                                           _mm512_cvtps_pd(_mm512_extractf32x8_ps(dl, 1))));
            }
        }
#else
        const int n_kt = k_sub / 8;
        for (int kt = 0; kt < n_kt; ++kt) {
            for (int t = 0; t < MAX_TOK; ++t) {
                double v[8], d[8];
                for (int i = 0; i < 8; ++i) v[i] = static_cast<double>(xf[static_cast<size_t>(t) * k_sub + 8 * kt + i]);
                detail::bfp_pair8(xd + static_cast<size_t>(kt) * 72 + t * 9,
                                  xd + XT_BYTES + static_cast<size_t>(kt) * 72 + t * 9, v, d);
                for (int i = 0; i < 8; ++i) xe[static_cast<size_t>(t) * k_sub + 8 * kt + i] = d[i];
            }
        }
#endif
        for (int b = 0; b < kb; ++b) {
            for (int t = 0; t < MAX_TOK; ++t) {
                double s[8], d[8];
                for (int g = 0; g < 8; ++g) {
                    double acc = 0.0;
                    const double* row = xe.data() + static_cast<size_t>(t) * k_sub + b * 256 + g * 32;
                    for (int k = 0; k < 32; ++k) acc += row[k];
                    s[g] = acc;
                }
                detail::bfp_pair8(xd + 2 * XT_BYTES + static_cast<size_t>(b) * 72 + t * 9,
                                  xd + 2 * XT_BYTES + XST_BYTES + static_cast<size_t>(b) * 72 + t * 9, s, d);
            }
        }
        x_bo_.sync_to_device();
    }

    /// Build DMA sequence for a single pass (rounds >= 1, sub_kb in [1..8]) over a V=2 / lm_head V=4 Q4_K BO.
    void build_seq(npu_sequence* seq, int rounds, int total_kb, int cb_start, int sub_kb, size_t w_base_bytes) {
        constexpr int y_arg = 0, w_arg = 1, x_arg = 2;
        const size_t w_base_bf16 = w_base_bytes / 2;
        const size_t W_STREAM_FULL_BF16 = static_cast<size_t>(total_kb) * Q4K_BLK_BYTES;       // 2 * total_kb * 4736 / 2
        const size_t W_COL_FULL_BF16 = 2 * W_STREAM_FULL_BF16;
        const size_t W_ROUND_FULL_BF16 = static_cast<size_t>(COLS) * W_COL_FULL_BF16;
        const uint32_t W_SUB_BF16 = static_cast<uint32_t>(static_cast<size_t>(sub_kb) * Q4K_BLK_BYTES);
        const size_t W_CB_OFF_BF16 = static_cast<size_t>(cb_start) * Q4K_BLK_BYTES;

        seq->clear_cmds();
        seq->npu_dma_memcpy_nd(
            1, x_arg, MM2S, IT[0], npu_bd_id(0), it_channel_0,
            {0, 0, 0, 0}, {1, 1, 1, static_cast<uint32_t>(X_BO_BYTES)}, {0, 0, 0, 1},
            X_PKT_ID, 0, false, aggressive_cache
        );
        for (int r = 0; r < rounds; ++r) {
            const int bo = (r % (LOOKAHEAD + 1)) * 3;
            const npu_bd_id bd_y = npu_bd_id(1 + bo);
            const npu_bd_id bd_wa = npu_bd_id(2 + bo);
            const npu_bd_id bd_wb = npu_bd_id(3 + bo);
            for (int col = 0; col < COLS; ++col) {
                const size_t w_col = w_base_bf16 + static_cast<size_t>(r) * W_ROUND_FULL_BF16 + static_cast<size_t>(col) * W_COL_FULL_BF16;
                const uint32_t wo_a = static_cast<uint32_t>(w_col + W_CB_OFF_BF16);
                const uint32_t wo_b = static_cast<uint32_t>(w_col + W_STREAM_FULL_BF16 + W_CB_OFF_BF16);
                const uint32_t yo = static_cast<uint32_t>(r * 8192 + col * 1024);
                seq->npu_dma_memcpy_nd(
                    2, y_arg, S2MM, IT[col], bd_y, it_channel_0,
                    {0, 0, 0, yo}, {1, 1, 1, 1024u}, {0, 0, 0, 1},
                    NO_PKT, 0, true, aggressive_cache
                );
                seq->npu_dma_memcpy_nd(
                    2, w_arg, MM2S, IT[col], bd_wa, it_channel_1,
                    {0, 0, 0, wo_a}, {1, 1, 1, W_SUB_BF16}, {0, 0, 0, 1},
                    NO_PKT, 0, false, aggressive_cache
                );
                seq->npu_dma_memcpy_nd(
                    2, w_arg, MM2S, IT[col], bd_wb, it_channel_0,
                    {0, 0, 0, wo_b}, {1, 1, 1, W_SUB_BF16}, {0, 0, 0, 1},
                    col == 0 ? W_PKT_ID : NO_PKT, 0, false, aggressive_cache
                );
                if (r > LOOKAHEAD - 1) {
                    seq->npu_dma_wait(IT[col], S2MM, it_channel_0);
                }
            }
        }
        const int tail = std::min(LOOKAHEAD, rounds);
        for (int col = 0; col < COLS; ++col) {
            for (int i = 0; i < tail; ++i) {
                seq->npu_dma_wait(IT[col], S2MM, it_channel_0);
            }
        }
        seq->cmds2seq();
    }

    /// Unpack raw NPU output `[rounds][8 cols][4 cores][4 rt][8 tok][8 ri]` into `[T, ldy]` FP32.
    static void unpack_y_f32(float* Y, int T, int M_logical, int ldy, const uint16_t* raw, bool accumulate) {
        const int rounds = (M_logical + M_PER_ROUND - 1) / M_PER_ROUND;
        for (int r = 0; r < rounds; ++r) {
            for (int col = 0; col < COLS; ++col) {
                for (int core = 0; core < 4; ++core) {
                    for (int rt = 0; rt < 4; ++rt) {
                        const int row0 = r * M_PER_ROUND + col * 128 + core * 32 + rt * 8;
                        if (row0 >= M_logical) continue;
                        const int n_ri = std::min(8, M_logical - row0);
                        const uint16_t* base = raw + static_cast<size_t>(r) * 8192 + col * 1024 + core * 256 + rt * 64;
                        for (int t = 0; t < T; ++t) {
                            const uint16_t* src = base + t * 8;
                            float* dst = Y + static_cast<size_t>(t) * ldy + row0;
                            if (accumulate) {
                                for (int ri = 0; ri < n_ri; ++ri) dst[ri] += detail::bf2f(src[ri]);
                            } else {
                                for (int ri = 0; ri < n_ri; ++ri) dst[ri] = detail::bf2f(src[ri]);
                            }
                        }
                    }
                }
            }
        }
    }

    /// Unpack raw NPU output into `[T, M_logical]` BF16 (e.g. for lm_head8 logits).
    static void unpack_y_bf16(bf16* Y, int T, int M_logical, int ldy, const uint16_t* raw) {
        const int rounds = (M_logical + M_PER_ROUND - 1) / M_PER_ROUND;
        #pragma omp parallel for schedule(static) num_threads(qwen4_avx512::hc_decode_threads()) if (rounds >= 32)
        for (int r = 0; r < rounds; ++r) {
            for (int col = 0; col < COLS; ++col) {
                for (int core = 0; core < 4; ++core) {
                    for (int rt = 0; rt < 4; ++rt) {
                        const int row0 = r * M_PER_ROUND + col * 128 + core * 32 + rt * 8;
                        if (row0 >= M_logical) continue;
                        const int n_ri = std::min(8, M_logical - row0);
                        const uint16_t* base = raw + static_cast<size_t>(r) * 8192 + col * 1024 + core * 256 + rt * 64;
                        for (int t = 0; t < T; ++t) {
                            std::memcpy(reinterpret_cast<void*>(Y + static_cast<size_t>(t) * ldy + row0), base + t * 8, static_cast<size_t>(n_ri) * sizeof(uint16_t));
                        }
                    }
                }
            }
        }
    }

    /// Execute Y[0..T-1, 0..M_logical-1] = X[0..T-1, 0..K-1] @ W^T on NPU (handles K=512, 2048, 4096).
    /// `W_bo` (buffer<u8> or buffer<bf16>) holds FLM Q4_K weights reordered with `vertical_blocks=2`
    /// (or `reorder_cpy_lm_head` V=4) at `w_base_bytes`.
    template <typename WBuf>
    void gemm_f32(
        float* Y,
        const float* X,
        int T,
        int M_padded,
        int M_logical,
        int K,
        int ldx,
        int ldy,
        WBuf& W_bo,
        size_t w_base_bytes
    ) {
        if (T < 1 || T > MAX_TOK) throw std::runtime_error("q4k_mm8: T must be 1..8");
        const int rounds = M_padded / M_PER_ROUND;
        const int total_kb = K / 256;
        if (rounds < 1 || rounds > max_rounds_) throw std::runtime_error("q4k_mm8: rounds out of range");

        bool first_pass = true;
        for (int cb0 = 0; cb0 < total_kb; cb0 += MAX_KB) {
            const int sub_kb = std::min(MAX_KB, total_kb - cb0);
            pack_x_f32(X, T, ldx, cb0 * 256, sub_kb * 256, rounds);
            auto& cached = get_or_build_run(W_bo, rounds, total_kb, cb0, sub_kb, w_base_bytes);
            cached.run.start();
            flm::npu::wait_for_completion(cached.run, "qwen4_q4k_mm8");
            y_bo_.sync_from_device_bytes(static_cast<size_t>(rounds) * 16384u);
            unpack_y_f32(Y, T, M_logical, ldy, y_bo_.data(), !first_pass);
            first_pass = false;
        }
    }

    /// Non-blocking handle for single-pass (`K <= MAX_D = 2048`) NPU q4k_mm8 execution,
    /// enabling lossless async NPU x CPU overlap (e.g. shared expert on NPU while CPU runs routed VNNI MoE).
    struct AsyncGemmHandle {
        flm_rt::run* run_ptr = nullptr;
        int T = 0;
        int M_logical = 0;
        int ldy = 0;
        int rounds = 0;
    };

    template <typename WBuf>
    AsyncGemmHandle start_gemm_f32_single(
        const float* X,
        int T,
        int M_padded,
        int M_logical,
        int K,
        int ldx,
        int ldy,
        WBuf& W_bo,
        size_t w_base_bytes
    ) {
        if (T < 1 || T > MAX_TOK || K > MAX_D) throw std::runtime_error("q4k_mm8: invalid async single-pass dims");
        const int rounds = M_padded / M_PER_ROUND;
        const int total_kb = K / 256;
        if (rounds < 1 || rounds > max_rounds_) throw std::runtime_error("q4k_mm8: rounds out of range");
        pack_x_f32(X, T, ldx, 0, K, rounds);
        auto& cached = get_or_build_run(W_bo, rounds, total_kb, 0, total_kb, w_base_bytes);
        cached.run.start();
        return AsyncGemmHandle{&cached.run, T, M_logical, ldy, rounds};
    }

    void finish_gemm_f32_single(float* Y, const AsyncGemmHandle& h) {
        if (!h.run_ptr) return;
        flm::npu::wait_for_completion(*h.run_ptr, "qwen4_q4k_mm8_async");
        y_bo_.sync_from_device_bytes(static_cast<size_t>(h.rounds) * 16384u);
        unpack_y_f32(Y, h.T, h.M_logical, h.ldy, y_bo_.data(), false);
    }

    /// Same as gemm_f32 but writes BF16 output (for lm_head8 / draft vocab logits).
    void gemm_bf16(
        bf16* Y,
        const float* X,
        int T,
        int M_padded,
        int M_logical,
        int K,
        int ldx,
        int ldy,
        buffer<u8>& W_bo,
        size_t w_base_bytes
    ) {
        if (T < 1 || T > MAX_TOK || K > MAX_D) throw std::runtime_error("q4k_mm8: invalid gemm_bf16 dims");
        const int rounds = M_padded / M_PER_ROUND;
        const int total_kb = K / 256;
        pack_x_f32(X, T, ldx, 0, K, rounds);
        auto& cached = get_or_build_run(W_bo, rounds, total_kb, 0, total_kb, w_base_bytes);
        cached.run.start();
        flm::npu::wait_for_completion(cached.run, "qwen4_q4k_mm8_bf16");
        y_bo_.sync_from_device_bytes(static_cast<size_t>(rounds) * 16384u);
        unpack_y_bf16(Y, T, M_logical, ldy, y_bo_.data());
    }

private:
    struct CachedEntry {
        npu_app app;
        flm_rt::run run;
    };

    struct Key {
        const void* bo_ptr;
        size_t w_base;
        int rounds;
        int total_kb;
        int cb0;
        int sub_kb;
        bool operator==(const Key& o) const {
            return bo_ptr == o.bo_ptr && w_base == o.w_base && rounds == o.rounds &&
                   total_kb == o.total_kb && cb0 == o.cb0 && sub_kb == o.sub_kb;
        }
    };

    struct KeyHash {
        size_t operator()(const Key& k) const {
            size_t h = reinterpret_cast<uintptr_t>(k.bo_ptr);
            h ^= k.w_base * 0x9e3779b97f4a7c15ULL;
            h ^= (static_cast<size_t>(k.rounds) << 16) ^ (static_cast<size_t>(k.total_kb) << 8) ^
                 (static_cast<size_t>(k.cb0) << 4) ^ static_cast<size_t>(k.sub_kb);
            return h;
        }
    };

    template <typename WBuf>
    CachedEntry& get_or_build_run(WBuf& W_bo, int rounds, int total_kb, int cb0, int sub_kb, size_t w_base_bytes) {
        const Key key{W_bo.data(), w_base_bytes, rounds, total_kb, cb0, sub_kb};
        auto it = cache_.find(key);
        if (it != cache_.end()) return it->second;
        CachedEntry entry;
        entry.app = mgr_->create_app();
        build_seq(entry.app.seq(), rounds, total_kb, cb0, sub_kb, w_base_bytes);
        entry.run = entry.app.create_run(y_bo_, W_bo, x_bo_);
        auto res = cache_.emplace(key, std::move(entry));
        return res.first->second;
    }

    npu_app_manager* mgr_ = nullptr;
    npu_app app_;
    buffer<uint8_t> x_bo_;
    buffer<uint16_t> y_bo_;
    int max_rounds_ = 0;
    bool ready_ = false;
    std::unordered_map<Key, CachedEntry, KeyHash> cache_;
};

}  // namespace qwen4_mm8
