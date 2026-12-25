// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#pragma once
/// \file lfm3_acc16.hpp
/// \brief Host side of dequant_mm_bfp16_acc16_512x1024 (MODEL_TYPE=SHARE_Q4_0) for LFM3 prefill.
///
/// Reads LFM3's existing Q4_0 weight buffers (5120 B per 32x256 block, pair-interleaved vblocks=2, and 512-row
/// [up | gate] slabs for FFN) with zero extra weight RAM. Supports plain projections (act=0) and fused SwiGLU
/// into compact bfp16 hidden tiles (act=5 -> x_hid=true for down_proj).
#include <algorithm>
#include <atomic>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>
#include <immintrin.h>
#include "npu_utils/npu_instr_utils.hpp"
#include "lfm3_cpu.hpp"

namespace lfm3_acc16 {

/// Sleeping thread pool for host stages between NPU dispatches (avoids libgomp spin starving XRT / NPU).
class host_pool {
public:
    explicit host_pool(int threads) : T(std::max(1, threads)) {
        for (int t = 1; t < T; t++) workers.emplace_back([this, t] { _work(t); });
    }
    ~host_pool() {
        stop.store(true, std::memory_order_release);
        gen.fetch_add(1, std::memory_order_release);
        gen.notify_all();
        for (std::thread& w : workers) w.join();
    }
    host_pool(const host_pool&) = delete;
    host_pool& operator=(const host_pool&) = delete;
    int threads() const { return T; }

    template <typename Fn>
    void run(int64_t n, Fn&& fn) {
        if (n <= 0) return;
        if (T <= 1 || n == 1) { fn(0, n, 0); return; }
        std::lock_guard<std::mutex> lk(mu);
        work_n = n;
        work_fn = [&](int64_t a, int64_t b, int tid) { fn(a, b, tid); };
        const int active = (int)std::min<int64_t>(T, n);
        work_active = active;
        done_cnt.store(0, std::memory_order_relaxed);
        gen.fetch_add(1, std::memory_order_release);
        gen.notify_all();
        const int64_t b0 = n / active + (0 < (n % active) ? 1 : 0);
        fn(0, b0, 0);
        if (active > 1) {
            while (done_cnt.load(std::memory_order_acquire) < active - 1) {
                int cur = done_cnt.load(std::memory_order_relaxed);
                if (cur < active - 1) done_cnt.wait(cur, std::memory_order_relaxed);
            }
        }
    }

private:
    void _work(int tid) {
        uint64_t seen = 0;
        for (;;) {
            // Brief user-space spin (~20 us) before futex wait to avoid 50-100 us kernel wakeup
            // between consecutive host stages, while still sleeping during multi-ms NPU dispatches.
            uint64_t cur = gen.load(std::memory_order_acquire);
            if (cur == seen) {
                for (int sp = 0; sp < 2000; sp++) {
                    _mm_pause();
                    cur = gen.load(std::memory_order_acquire);
                    if (cur != seen) break;
                }
            }
            if (cur == seen) gen.wait(seen, std::memory_order_acquire);
            if (stop.load(std::memory_order_acquire)) return;
            seen = gen.load(std::memory_order_acquire);
            if (tid < work_active) {
                const int64_t base = work_n / work_active;
                const int64_t rem = work_n % work_active;
                const int64_t a = tid * base + std::min<int64_t>(tid, rem);
                const int64_t b = a + base + (tid < rem ? 1 : 0);
                work_fn(a, b, tid);
                if (done_cnt.fetch_add(1, std::memory_order_release) + 1 == work_active - 1)
                    done_cnt.notify_one();
            }
        }
    }

    int T = 1;
    std::vector<std::thread> workers;
    std::mutex mu;
    std::atomic<uint64_t> gen{0};
    std::atomic<bool> stop{false};
    std::atomic<int> done_cnt{0};
    int64_t work_n = 0;
    int work_active = 1;
    std::function<void(int64_t, int64_t, int)> work_fn;
};

inline host_pool& prefill_pool() {
    static host_pool p(lfm3_cpu::host_threads());
    return p;
}

// RTP addresses (check_rtp.py verified: identical across all 32 cores)
static constexpr uint32_t K_DIV_K_ADDR = 5376;   // Din / 256
static constexpr uint32_t ACT_ADDR     = 5440;   // 0 none, 1 silu, 5 GLU -> compact bfp16 x

static constexpr uint32_t ROUND_M = 512, ROUND_N = 1024, K_SLICE = 256;
static constexpr uint32_t TILE_BYTES = 72;
static constexpr uint32_t QW_BLOCK_BYTES = 5120;
static constexpr uint32_t QW_BLOCK_WORDS = QW_BLOCK_BYTES / 4; // 1280

// Lockstep with dequant_mm_bfp16_acc16_512x1024 SHARE compact act == 5 layout
static constexpr uint32_t HID_REGION_BYTES_S = 72 * 1024;
static constexpr uint32_t HID_SCRATCH_WORDS_S = 23552;

inline size_t x_bytes(size_t rows, uint32_t Din) { return rows * Din / 8 * 9; }
inline size_t hid_bytes_s(size_t rows, uint32_t channels) {
    return (rows / 256) * (channels / K_SLICE) * HID_REGION_BYTES_S + (size_t)HID_SCRATCH_WORDS_S * 4;
}

/// Pack 16 fp32 values into two bfp16ebs8 blocks (9 B each: 1 shared exponent + 8 signed int8 mantissas).
/// Zero stack spills (direct XMM register extraction, matching qwen3_5vl_acc16.hpp).
inline void pack16_f32(__m512 vf, uint8_t* d0, uint8_t* d1) {
    const __m512i e_min = _mm512_set1_epi32(6);
    const __m512i e_mask = _mm512_set1_epi32(0xFF);
    const __m512i bias = _mm512_set1_epi32(260);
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

inline void pack16_bf16(const uint16_t* src, uint8_t* d0, uint8_t* d1) {
    pack16_f32(lfm3_cpu::bf16_to_f32_16(src), d0, d1);
}

/// Zero one 8-row group of bfp16 x tiles.
inline void zero_x_group(uint8_t* dst, uint32_t Din) {
    std::memset(dst, 0, (size_t)(Din / 8) * TILE_BYTES);
}

/// Pack a single row `r` (0..7) within an 8-row group into bfp16 tiles.
inline void pack_row_bf16(uint8_t* grp_dst, int r, const uint16_t* src, uint32_t Din) {
    const uint32_t kt_n = Din / 8;
    uint8_t* d = grp_dst + (size_t)r * 9;
    for (uint32_t kt = 0; kt < kt_n; kt += 2, src += 16, d += 2 * TILE_BYTES)
        pack16_bf16(src, d, d + TILE_BYTES);
}

/// Pack `L_padded` rows of bf16 into bfp16 x tiles; rows outside `[r0, r0 + n)` are zeroed.
inline void pack_x_bf16(uint8_t* dst, const uint16_t* src_full, int L_padded, int r0, int n, uint32_t Din, int) {
    const uint32_t groups = (uint32_t)L_padded / 8;
    const size_t grp_bytes = (size_t)(Din / 8) * TILE_BYTES;
    prefill_pool().run(groups, [&](int64_t g0, int64_t g1, int) {
        for (int64_t g = g0; g < g1; g++) {
            uint8_t* gd = dst + (size_t)g * grp_bytes;
            const int row_base = (int)g * 8;
            if (row_base + 8 <= r0 || row_base >= r0 + n) {
                std::memset(gd, 0, grp_bytes);
                continue;
            }
            for (int r = 0; r < 8; r++) {
                const int row = row_base + r;
                if (row < r0 || row >= r0 + n) {
                    uint8_t* d = gd + (size_t)r * 9;
                    for (uint32_t kt = 0; kt < Din / 8; kt++, d += TILE_BYTES) std::memset(d, 0, 9);
                } else {
                    pack_row_bf16(gd, r, src_full + (size_t)row * Din, Din);
                }
            }
        }
    });
}

/// Fused RMSNorm + K-tiled contiguous bfp16 x packing for rows `[r0, r0 + n)` (zeros padding rows).
/// Inner loop over r=0..7 writes 144 contiguous bytes per (kt, kt+1) tile pair and loads norm_w once per 8 rows.
inline void rms_norm_pack_x(uint8_t* x_bfp, uint16_t* xr_opt, const uint16_t* res_rows,
                            const uint16_t* norm_w, int L_padded, int r0, int n, uint32_t D, float eps, int) {
    const uint32_t groups = (uint32_t)L_padded / 8;
    const uint32_t kt_n = D / 8;
    const size_t grp_bytes = (size_t)kt_n * TILE_BYTES;
    prefill_pool().run(groups, [&](int64_t g0, int64_t g1, int) {
        for (int64_t g = g0; g < g1; g++) {
            uint8_t* gd = x_bfp + (size_t)g * grp_bytes;
            const int row_base = (int)g * 8;
            if (row_base + 8 <= r0 || row_base >= r0 + n) {
                std::memset(gd, 0, grp_bytes);
                continue;
            }
            float inv_rms[8];
            const uint16_t* src_p[8];
            uint16_t* xr_p[8];
            for (int r = 0; r < 8; r++) {
                const int row = row_base + r;
                if (row < r0 || row >= r0 + n) {
                    src_p[r] = nullptr; xr_p[r] = nullptr; inv_rms[r] = 0.0f;
                } else {
                    const int t = row - r0;
                    const uint16_t* src = res_rows + (size_t)t * D;
                    src_p[r] = src;
                    xr_p[r] = xr_opt ? (xr_opt + (size_t)t * D) : nullptr;
                    __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
                    for (uint32_t d = 0; d < D; d += 32) {
                        __m512 v0 = lfm3_cpu::bf16_to_f32_16(src + d);
                        __m512 v1 = lfm3_cpu::bf16_to_f32_16(src + d + 16);
                        acc0 = _mm512_fmadd_ps(v0, v0, acc0);
                        acc1 = _mm512_fmadd_ps(v1, v1, acc1);
                    }
                    inv_rms[r] = 1.0f / std::sqrt(_mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1)) / (float)D + eps);
                }
            }
            // K-outer, r-inner: writes 2 contiguous 72 B tiles (144 B) at a time with zero cache-line thrashing
            for (uint32_t d = 0; d < D; d += 16) {
                const __m512 nw = lfm3_cpu::bf16_to_f32_16(norm_w + d);
                uint8_t* tile0 = gd + (size_t)(d / 8) * TILE_BYTES;
                for (int r = 0; r < 8; r++) {
                    uint8_t* d0 = tile0 + (size_t)r * 9;
                    if (!src_p[r]) {
                        std::memset(d0, 0, 9);
                        std::memset(d0 + TILE_BYTES, 0, 9);
                    } else {
                        __m512 vb = lfm3_cpu::round_bf16_f32_16(
                            _mm512_mul_ps(_mm512_mul_ps(lfm3_cpu::bf16_to_f32_16(src_p[r] + d), _mm512_set1_ps(inv_rms[r])), nw));
                        if (xr_p[r]) lfm3_cpu::f32_to_bf16_16(xr_p[r] + d, vb);
                        pack16_f32(vb, d0, d0 + TILE_BYTES);
                    }
                }
            }
        }
    });
}

/// Fused post-norm + residual + next RMSNorm + K-tiled contiguous bfp16 pack for rows [row_start, row_end).
inline void post_res_and_norm_pack_x_range(uint8_t* x_bfp, uint16_t* xr_opt, uint16_t* res_rows, const uint16_t* o_full,
                                           const uint16_t* post_norm_w, const uint16_t* next_norm_w,
                                           int row_start, int row_end, int r0, int n, uint32_t D, float eps,
                                           uint16_t* tap_dst = nullptr, size_t tap_stride = 0) {
    const int g_start = row_start / 8, g_end = row_end / 8;
    const uint32_t kt_n = D / 8;
    const size_t grp_bytes = (size_t)kt_n * TILE_BYTES;
    prefill_pool().run(g_end - g_start, [&](int64_t a, int64_t b, int) {
        for (int64_t gi = a; gi < b; gi++) {
            const int g = g_start + (int)gi;
            uint8_t* gd = x_bfp + (size_t)g * grp_bytes;
            const int row_base = g * 8;
            if (row_base + 8 <= r0 || row_base >= r0 + n) {
                std::memset(gd, 0, grp_bytes);
                continue;
            }
            float inv2[8];
            uint16_t* rrow_p[8];
            uint16_t* xr_p[8];
            // Step 1: update the 8 residual rows (32 KB fits in L1D) and compute inv_rms for next_norm
            for (int r = 0; r < 8; r++) {
                const int row = row_base + r;
                if (row < r0 || row >= r0 + n) {
                    rrow_p[r] = nullptr; xr_p[r] = nullptr; inv2[r] = 0.0f;
                    continue;
                }
                const int t = row - r0;
                const uint16_t* orow = o_full + (size_t)row * D;
                uint16_t* rrow = res_rows + (size_t)t * D;
                rrow_p[r] = rrow;
                xr_p[r] = xr_opt ? (xr_opt + (size_t)t * D) : nullptr;
                __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
                for (uint32_t d = 0; d < D; d += 32) {
                    __m512 v0 = lfm3_cpu::bf16_to_f32_16(orow + d);
                    __m512 v1 = lfm3_cpu::bf16_to_f32_16(orow + d + 16);
                    acc0 = _mm512_fmadd_ps(v0, v0, acc0);
                    acc1 = _mm512_fmadd_ps(v1, v1, acc1);
                }
                const __m512 vinv1 = _mm512_set1_ps(1.0f / std::sqrt(_mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1)) / (float)D + eps));
                __m512 n0 = _mm512_setzero_ps(), n1 = _mm512_setzero_ps();
                for (uint32_t d = 0; d < D; d += 32) {
                    __m512 o0 = lfm3_cpu::round_bf16_f32_16(_mm512_mul_ps(_mm512_mul_ps(lfm3_cpu::bf16_to_f32_16(orow + d), vinv1),
                                                                          lfm3_cpu::bf16_to_f32_16(post_norm_w + d)));
                    __m512 o1 = lfm3_cpu::round_bf16_f32_16(_mm512_mul_ps(_mm512_mul_ps(lfm3_cpu::bf16_to_f32_16(orow + d + 16), vinv1),
                                                                          lfm3_cpu::bf16_to_f32_16(post_norm_w + d + 16)));
                    __m512 u0 = lfm3_cpu::round_bf16_f32_16(_mm512_add_ps(lfm3_cpu::bf16_to_f32_16(rrow + d), o0));
                    __m512 u1 = lfm3_cpu::round_bf16_f32_16(_mm512_add_ps(lfm3_cpu::bf16_to_f32_16(rrow + d + 16), o1));
                    lfm3_cpu::f32_to_bf16_16(rrow + d, u0);
                    lfm3_cpu::f32_to_bf16_16(rrow + d + 16, u1);
                    n0 = _mm512_fmadd_ps(u0, u0, n0);
                    n1 = _mm512_fmadd_ps(u1, u1, n1);
                }
                if (tap_dst) std::memcpy(tap_dst + (size_t)t * tap_stride, rrow, (size_t)D * sizeof(uint16_t));
                inv2[r] = 1.0f / std::sqrt(_mm512_reduce_add_ps(_mm512_add_ps(n0, n1)) / (float)D + eps);
            }
            // Step 2: K-outer, r-inner packing from L1-resident rrow_p[0..7] -> contiguous 144 B writes into gd
            for (uint32_t d = 0; d < D; d += 16) {
                const __m512 nw = lfm3_cpu::bf16_to_f32_16(next_norm_w + d);
                uint8_t* tile0 = gd + (size_t)(d / 8) * TILE_BYTES;
                for (int r = 0; r < 8; r++) {
                    uint8_t* d0 = tile0 + (size_t)r * 9;
                    if (!rrow_p[r]) {
                        std::memset(d0, 0, 9);
                        std::memset(d0 + TILE_BYTES, 0, 9);
                    } else {
                        __m512 vb = lfm3_cpu::round_bf16_f32_16(
                            _mm512_mul_ps(_mm512_mul_ps(lfm3_cpu::bf16_to_f32_16(rrow_p[r] + d), _mm512_set1_ps(inv2[r])), nw));
                        if (xr_p[r]) lfm3_cpu::f32_to_bf16_16(xr_p[r] + d, vb);
                        pack16_f32(vb, d0, d0 + TILE_BYTES);
                    }
                }
            }
        }
    });
}

inline void post_res_and_norm_pack_x(uint8_t* x_bfp, uint16_t* xr_opt, uint16_t* res_rows, const uint16_t* o_full,
                                     const uint16_t* post_norm_w, const uint16_t* next_norm_w,
                                     int L_padded, int r0, int n, uint32_t D, float eps, int,
                                     uint16_t* tap_dst = nullptr, size_t tap_stride = 0) {
    post_res_and_norm_pack_x_range(x_bfp, xr_opt, res_rows, o_full, post_norm_w, next_norm_w,
                                   0, L_padded, r0, n, D, eps, tap_dst, tap_stride);
}

/// Fused per-head attention output gate + K-tiled contiguous bfp16 x packing (zeros padding rows).
inline void attn_gate_pack_x(uint8_t* x_bfp, const uint16_t* mixer_full, const uint16_t* gate,
                             int L_padded, int r0, int n, uint32_t nh, uint32_t DH, int) {
    const uint32_t DQ = nh * DH;
    const uint32_t groups = (uint32_t)L_padded / 8;
    const uint32_t kt_n = DQ / 8;
    const size_t grp_bytes = (size_t)kt_n * TILE_BYTES;
    prefill_pool().run(groups, [&](int64_t g0, int64_t g1, int) {
        for (int64_t g = g0; g < g1; g++) {
            uint8_t* gd = x_bfp + (size_t)g * grp_bytes;
            const int row_base = (int)g * 8;
            if (row_base + 8 <= r0 || row_base >= r0 + n) {
                std::memset(gd, 0, grp_bytes);
                continue;
            }
            for (uint32_t hd = 0; hd < nh; hd++) {
                float gv[8];
                const uint16_t* mp[8];
                for (int r = 0; r < 8; r++) {
                    const int row = row_base + r;
                    if (row < r0 || row >= r0 + n) { mp[r] = nullptr; gv[r] = 0.0f; }
                    else {
                        const int t = row - r0;
                        mp[r] = mixer_full + (size_t)row * DQ + (size_t)hd * DH;
                        gv[r] = lfm3_cpu::bf2f(gate[(size_t)t * nh + hd]);
                    }
                }
                for (uint32_t d = 0; d < DH; d += 16) {
                    uint8_t* tile0 = gd + (size_t)((hd * DH + d) / 8) * TILE_BYTES;
                    for (int r = 0; r < 8; r++) {
                        uint8_t* d0 = tile0 + (size_t)r * 9;
                        if (!mp[r]) { std::memset(d0, 0, 9); std::memset(d0 + TILE_BYTES, 0, 9); }
                        else {
                            __m512 v = lfm3_cpu::round_bf16_f32_16(_mm512_mul_ps(lfm3_cpu::bf16_to_f32_16(mp[r] + d), _mm512_set1_ps(gv[r])));
                            pack16_f32(v, d0, d0 + TILE_BYTES);
                        }
                    }
                }
            }
        }
    });
}

/// 32-core switched flash attention (MuseGlimmer/prefill_overlay, variant attn_gqa4: 4 CUs x 4 Q heads,
/// 1 independent KV shim per CU -> 16 Q / 4 KV in 1 round, DH = 128, causal or sliding window).
inline void gen_switched_attn_gqa4_seq(npu_sequence* seq, uint32_t L_begin, uint32_t L_wanted, int MAX_L,
                                       int window, int DH, int Heads, int KV_Heads) {
    constexpr uint32_t ATTN_RTP_ADDR = 64768;
    constexpr uint32_t ATTN_OP_LOCK_REG = 0x1F000 + 16 * 15;
    constexpr uint32_t ATTN_OP_ID = 2;
    constexpr uint32_t ATTN_RTP_OP = 0, ATTN_RTP_CALLS = 1, ATTN_RTP_SWITCHED = 2;
    constexpr uint32_t ATTN_RTP_L_BEGIN = 8, ATTN_RTP_L_CHUNKS = 9, ATTN_RTP_WINDOW = 10, ATTN_RTP_SINK = 12;
    constexpr float NO_SINK = -0x1.FEp127f;
    static constexpr npu_tiles IT[4][2] = {{IT0, IT1}, {IT2, IT3}, {IT4, IT5}, {IT6, IT7}};
    const int lc = 16;
    const int num_cu = 4;
    const int heads_per_cu = 4;
    const int head_rounds = Heads / (num_cu * heads_per_cu);
    const int heads_per_col = KV_Heads / 2;   // 2 bands of 2 KV heads (matches lfm3_desc::kv_index)
    const int data_per_round = lc * 8;        // 128
    const int Q_chunks = (int)L_wanted / data_per_round;
    const size_t KV_HALF_ELEMS = (size_t)MAX_L * KV_Heads * DH;
    assert(L_wanted % data_per_round == 0 && Heads == num_cu * heads_per_cu * head_rounds && KV_Heads == 4 && DH == 128);

    seq->clear_cmds();
    for (int r = 0; r < 4; r++) {
        for (int c = 0; c < 8; c++) {
            for (int h = 0; h < head_rounds; h++)
                for (int k = 0; k < heads_per_cu; k++)
                    seq->rtp_write(get_tile(r + 2, c), ATTN_RTP_ADDR + 4 * (ATTN_RTP_SINK + heads_per_cu * h + k),
                                   std::bit_cast<uint32_t>(NO_SINK));
            seq->rtp_write(get_tile(r + 2, c), ATTN_RTP_ADDR + 4 * ATTN_RTP_L_BEGIN, L_begin);
            seq->rtp_write(get_tile(r + 2, c), ATTN_RTP_ADDR + 4 * ATTN_RTP_L_CHUNKS, (uint32_t)Q_chunks);
            seq->rtp_write(get_tile(r + 2, c), ATTN_RTP_ADDR + 4 * ATTN_RTP_WINDOW, (uint32_t)window);
            seq->rtp_write(get_tile(r + 2, c), ATTN_RTP_ADDR + 4 * ATTN_RTP_OP, ATTN_OP_ID);
            seq->rtp_write(get_tile(r + 2, c), ATTN_RTP_ADDR + 4 * ATTN_RTP_CALLS, (uint32_t)head_rounds);
            seq->rtp_write(get_tile(r + 2, c), ATTN_RTP_ADDR + 4 * ATTN_RTP_SWITCHED, 1u);
        }
    }
    for (int r = 0; r < 4; r++)
        for (int c = 0; c < 8; c++)
            seq->rtp_write(get_tile(r + 2, c), ATTN_OP_LOCK_REG, 1u);

    const uint32_t row_stride = (uint32_t)(DH * heads_per_col);
    for (int head = 0; head < head_rounds; head++) {
        for (int round = 0; round < Q_chunks; round++) {
            const int Lq_current = (int)L_begin + round * data_per_round;
            const int kv_begin = std::max(Lq_current - window + 1, 0) / data_per_round * data_per_round;
            const int kv_length = (Lq_current + 2 * data_per_round - 1 - kv_begin) / data_per_round * data_per_round;
            const int bd_offset = (round % 2) * 8;
            const uint32_t nb = (uint32_t)kv_length / 128;
            const uint32_t g = (nb + 1023) / 1024;
            const uint32_t rest = nb % g;
            const std::vector<uint32_t> kv_size = {1, nb / g, 128 * g, (uint32_t)DH};
            const std::vector<uint32_t> kv_stride = {0, 128 * g * row_stride, row_stride, 1};
            const std::vector<uint32_t> rest_size = {1, 1, 128 * rest, (uint32_t)DH};
            const std::vector<uint32_t> rest_stride = {0, 0, row_stride, 1};
            const size_t rest_offset = (size_t)(nb - rest) * 128 * row_stride;

            for (int cu = 0; cu < num_cu; cu++) {
                const int head_offset = head * (num_cu * heads_per_cu) + cu * heads_per_cu;
                for (int col = 0; col < 2; col++) {
                    const size_t y_offset =
                        (size_t)head_offset * DH + (size_t)(round * data_per_round + col * lc * 4) * DH * Heads;
                    seq->npu_dma_memcpy_nd(2, 0, S2MM, IT[cu][col], (npu_bd_id)(bd_offset + 0), it_channel_0,
                                           {0, 0, 0, (uint32_t)y_offset},
                                           {1, (uint32_t)heads_per_cu, (uint32_t)(4 * lc), (uint32_t)DH},
                                           {0, (uint32_t)DH, (uint32_t)(DH * Heads), 1}, -1, 0, true, aggressive_cache);
                }
                const size_t q_offset = (size_t)head_offset * DH + (size_t)round * data_per_round * DH * Heads;
                seq->npu_dma_memcpy_nd(2, 1, MM2S, IT[cu][0], (npu_bd_id)(bd_offset + 1), it_channel_0,
                                       {0, 0, 0, (uint32_t)q_offset},
                                       {1, (uint32_t)heads_per_cu, (uint32_t)(lc * 4), (uint32_t)DH},
                                       {0, (uint32_t)DH, (uint32_t)(DH * Heads), 1}, -1, 0, false, aggressive_cache);
                seq->npu_dma_memcpy_nd(2, 1, MM2S, IT[cu][0], (npu_bd_id)(bd_offset + 2), it_channel_1,
                                       {0, 0, 0, (uint32_t)(q_offset + (size_t)lc * 4 * DH * Heads)},
                                       {1, (uint32_t)heads_per_cu, (uint32_t)(lc * 4), (uint32_t)DH},
                                       {0, (uint32_t)DH, (uint32_t)(DH * Heads), 1}, -1, 0, false, aggressive_cache);

                // Each CU streams its own independent KV head on IT[cu][1]
                const int kv_head = head_offset / heads_per_cu;
                const size_t k_offset = (size_t)(kv_head / heads_per_col) * MAX_L * DH * heads_per_col
                                        + (size_t)(kv_head % heads_per_col) * DH + (size_t)kv_begin * DH * heads_per_col;
                const size_t v_offset = k_offset + KV_HALF_ELEMS;
                seq->npu_dma_memcpy_nd(2, 2, MM2S, IT[cu][1], (npu_bd_id)(bd_offset + 3), it_channel_0,
                                       {0, 0, 0, (uint32_t)k_offset}, kv_size, kv_stride, -1, 0, false, aggressive_cache);
                if (rest)
                    seq->npu_dma_memcpy_nd(2, 2, MM2S, IT[cu][1], (npu_bd_id)(bd_offset + 5), it_channel_0,
                                           {0, 0, 0, (uint32_t)(k_offset + rest_offset)}, rest_size, rest_stride, -1, 0,
                                           false, aggressive_cache);
                seq->npu_dma_memcpy_nd(2, 2, MM2S, IT[cu][1], (npu_bd_id)(bd_offset + 4), it_channel_1,
                                       {0, 0, 0, (uint32_t)v_offset}, kv_size, kv_stride, -1, 0, false, aggressive_cache);
                if (rest)
                    seq->npu_dma_memcpy_nd(2, 2, MM2S, IT[cu][1], (npu_bd_id)(bd_offset + 6), it_channel_1,
                                           {0, 0, 0, (uint32_t)(v_offset + rest_offset)}, rest_size, rest_stride, -1, 0,
                                           false, aggressive_cache);
            }
            if (round > 0) {
                for (int cu = 0; cu < num_cu; cu++)
                    for (int col = 0; col < 2; col++) seq->npu_dma_wait(IT[cu][col], S2MM, it_channel_0);
            }
        }
        for (int cu = 0; cu < num_cu; cu++)
            for (int col = 0; col < 2; col++) seq->npu_dma_wait(IT[cu][col], S2MM, it_channel_0);
    }
    seq->cmds2seq();
}

/// Generate NPU instruction sequence for SHARE_Q4_0 (rows % 512 == 0, Din % 256 == 0, Dout % 1024 == 0).
/// `scratch_byte_off`: optional byte offset of the 92 KB act==5 scratch tail (0 = immediately after rows).
inline void gen_seq(npu_sequence* seq, uint32_t rows, uint32_t Din, uint32_t Dout,
                    size_t w_offset, size_t y_offset, int act, size_t x_offset = 0,
                    uint32_t y_pitch = 0, bool x_hid = false, size_t scratch_byte_off = 0) {
    static constexpr npu_tiles IT[8] = {IT0, IT1, IT2, IT3, IT4, IT5, IT6, IT7};
    const bool glu = act == 3 || act == 5;
    assert(rows % ROUND_M == 0 && Din % K_SLICE == 0 && Dout % ROUND_N == 0);
    assert(act == 0 || act == 1 || act == 3 || act == 5);
    assert(!x_hid || Din / K_SLICE <= 64);
    if (y_pitch == 0) y_pitch = Dout;
    assert(w_offset % 4 == 0 && x_offset % 4 == 0 && y_offset % 2 == 0);

    const uint32_t slices = Din / K_SLICE;
    const uint32_t pair_words = 2 * QW_BLOCK_WORDS;   // 2560 words (8 x 320 for shim BD dim <= 1023)
    const uint32_t pair_all_k = slices * pair_words;
    const uint32_t x_row8_words = Din / 8 * TILE_BYTES / 4;

    seq->clear_cmds();
    for (int row = 2; row < 6; row++)
        for (uint32_t col = 0; col < 8; col++) {
            seq->rtp_write(get_tile(row, col), K_DIV_K_ADDR, slices);
            seq->rtp_write(get_tile(row, col), ACT_ADDR, act);
        }

    uint32_t round = 0;
    auto emit = [&](uint32_t rm, auto pair, uint32_t pair_step, auto col) {
        const uint32_t bd_offset = (round % 2) * 8;
        const npu_bd_id y_bd = npu_bd_id(0 + bd_offset), x_bd = npu_bd_id(1 + bd_offset),
                        w_bd = npu_bd_id(2 + bd_offset), y2_bd = npu_bd_id(3 + bd_offset);
        for (uint32_t c = 0; c < 8; c++) {
            const uint32_t w_word = (uint32_t)(w_offset / 4) + pair(c) * pair_all_k;
            seq->npu_dma_memcpy_nd(4, 2, MM2S, IT[c], w_bd, it_channel_1,
                {0, 0, 0, w_word}, {slices, 2, 8, pair_words / 8}, {pair_words, pair_step * pair_all_k, pair_words / 8, 1},
                -1, 0, false, aggressive_cache);
            const uint32_t a = c / 2, ycol = col(2 * a) + 256 * (a % 2);
            if (act == 5) {
                const uint32_t region = (2 * rm + c % 2) * (Dout / 512) + ycol / 512;
                const uint32_t y_word = (uint32_t)(y_offset / 2) + region * (HID_REGION_BYTES_S / 4) + (a % 2) * (HID_REGION_BYTES_S / 8);
                const uint32_t s_word = scratch_byte_off
                    ? (uint32_t)(scratch_byte_off / 4)
                    : (uint32_t)(y_offset / 2) + (rows / 256) * (Dout / 512) * (HID_REGION_BYTES_S / 4);
                seq->npu_dma_memcpy_nd(4, 0, S2MM, IT[c], y_bd, it_channel_0,
                    {0, 0, 0, y_word}, {1, 72, 4, 32}, {0, 32, HID_REGION_BYTES_S / 32, 1}, -1, 0, true);
                seq->npu_dma_memcpy_nd(4, 0, S2MM, IT[c], y2_bd, it_channel_0,
                    {0, 0, 0, s_word}, {1, 1, 1, HID_SCRATCH_WORDS_S}, {0, 0, 0, 1}, -1, 0, true);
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
                    {0, 0, 0, x_word}, {slices, 32, 4, 4 * TILE_BYTES / 4}, {HID_REGION_BYTES_S / 4, 4 * TILE_BYTES / 4, HID_REGION_BYTES_S / 32, 1});
            } else {
                const uint32_t x_word = (uint32_t)(x_offset / 4) + (64 * rm + 32 * (i / 2)) * x_row8_words + (i % 2) * (16 * TILE_BYTES / 4);
                seq->npu_dma_memcpy_nd(4, 1, MM2S, IT[2 * i], x_bd, it_channel_0,
                    {0, 0, 0, x_word}, {1, slices, 32, 16 * TILE_BYTES / 4}, {0, 32 * TILE_BYTES / 4, x_row8_words, 1});
            }
        }
        if (round > 0)
            for (uint32_t c = 0; c < 8; c++) {
                seq->npu_dma_wait(IT[c], S2MM, it_channel_0);
                if (act == 5) seq->npu_dma_wait(IT[c], S2MM, it_channel_0);
            }
        round++;
    };

    const uint32_t rounds_m = rows / ROUND_M, rounds_n = Dout / ROUND_N;
    for (uint32_t rm = 0; rm < rounds_m; rm++) {
        for (uint32_t rn = 0; rn < rounds_n; rn++) {
            if (glu)
                emit(rm, [&](uint32_t c) { return 16 * rn + c; }, 8, [&](uint32_t c) { return ROUND_N * rn + 512 * (c / 4); });
            else
                emit(rm, [&](uint32_t c) { return 16 * rn + 2 * c; }, 1, [&](uint32_t c) { return ROUND_N * rn + 512 * (c / 4); });
        }
    }
    for (uint32_t c = 0; c < 8; c++) {
        seq->npu_dma_wait(IT[c], S2MM, it_channel_0);
        if (act == 5) seq->npu_dma_wait(IT[c], S2MM, it_channel_0);
    }
    seq->cmds2seq();
}

}  // namespace lfm3_acc16
