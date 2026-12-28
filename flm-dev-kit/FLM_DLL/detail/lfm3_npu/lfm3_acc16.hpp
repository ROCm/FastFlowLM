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

    struct active_guard {
        host_pool& p;
        explicit active_guard(host_pool& pool) : p(pool) { p.prefill_active.store(true, std::memory_order_release); }
        ~active_guard() { p.prefill_active.store(false, std::memory_order_release); }
    };

    template <typename Fn>
    void run(int64_t n, Fn&& fn, bool dynamic = false, int64_t min_chunk = 1) {
        if (n <= 0) return;
        if (T <= 1 || n == 1) { fn(0, n, 0); return; }
        std::lock_guard<std::mutex> lk(mu);
        work_n = n;
        work_fn = [&](int64_t a, int64_t b, int tid) { fn(a, b, tid); };
        const int active = (int)std::min<int64_t>(T, n);
        work_active = active;
        // Dynamic work-stealing balances heterogeneous Zen 5 + Zen 5c cores (only used when fn has zero BO sync ioctls!)
        work_dynamic = dynamic && (n >= active * 2);
        work_chunk = std::max<int64_t>(min_chunk, n / (active * 8));
        next_idx.store(0, std::memory_order_relaxed);
        done_cnt.store(0, std::memory_order_relaxed);
        gen.fetch_add(1, std::memory_order_release);
        gen.notify_all();
        if (work_dynamic) {
            for (;;) {
                const int64_t a = next_idx.fetch_add(work_chunk, std::memory_order_relaxed);
                if (a >= n) break;
                fn(a, std::min(n, a + work_chunk), 0);
            }
        } else {
            const int64_t b0 = n / active + (0 < (n % active) ? 1 : 0);
            fn(0, b0, 0);
        }
        if (T > 1) {
            while (done_cnt.load(std::memory_order_acquire) < T - 1) {
                int cur = done_cnt.load(std::memory_order_relaxed);
                if (cur < T - 1) done_cnt.wait(cur, std::memory_order_relaxed);
            }
        }
    }

private:
    void _work(int tid) {
        uint64_t seen = 0;
        for (;;) {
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
                if (work_dynamic) {
                    for (;;) {
                        const int64_t a = next_idx.fetch_add(work_chunk, std::memory_order_relaxed);
                        if (a >= work_n) break;
                        work_fn(a, std::min(work_n, a + work_chunk), tid);
                    }
                } else {
                    const int64_t base = work_n / work_active;
                    const int64_t rem = work_n % work_active;
                    const int64_t a = tid * base + std::min<int64_t>(tid, rem);
                    const int64_t b = a + base + (tid < rem ? 1 : 0);
                    work_fn(a, b, tid);
                }
            }
            if (done_cnt.fetch_add(1, std::memory_order_release) + 1 == T - 1)
                done_cnt.notify_one();
        }
    }

    int T = 1;
    std::vector<std::thread> workers;
    std::mutex mu;
    std::atomic<uint64_t> gen{0};
    std::atomic<bool> stop{false};
    std::atomic<bool> prefill_active{false};
    std::atomic<int> done_cnt{0};
    std::atomic<int64_t> next_idx{0};
    int64_t work_n = 0;
    int64_t work_chunk = 1;
    int work_active = 1;
    bool work_dynamic = false;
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
    }, true, 4);
}

/// Fused RMSNorm + K-tiled contiguous bfp16 x packing for rows `[r0, r0 + n)` (zeros padding rows).
/// Inner loop over r=0..7 writes 144 contiguous bytes per (kt, kt+1) tile pair and loads norm_w once per 8 rows.
inline void rms_norm_pack_x(uint8_t* x_bfp, uint16_t* xr_opt, const uint16_t* res_rows,
                            const uint16_t* norm_w, int L_padded, int r0, int n, uint32_t D, float eps, int,
                            size_t res_stride = 0) {
    if (res_stride == 0) res_stride = D;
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
                    const uint16_t* src = res_rows + (size_t)t * res_stride;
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
    }, true, 4);
}

/// Fused post-norm + residual + next RMSNorm + K-tiled contiguous bfp16 pack for rows [row_start, row_end).
/// When `o_bo` / `x_bo` are non-null, each worker thread syncs its own exact 4 KB page-aligned slice
/// (16 rows = 16 pages of o_bo, 9 pages of x_bo) directly inside the pool with zero extra barriers or L2 snoops.
inline void post_res_and_norm_pack_x_range(uint8_t* x_bfp, uint16_t* xr_opt, uint16_t* res_rows, const uint16_t* o_full,
                                           const uint16_t* post_norm_w, const uint16_t* next_norm_w,
                                           int row_start, int row_end, int r0, int n, uint32_t D, float eps,
                                           uint16_t* tap_dst = nullptr, size_t tap_stride = 0,
                                           bytes* o_bo = nullptr, bytes* x_bo = nullptr, size_t res_stride = 0) {
    if (res_stride == 0) res_stride = D;
    const int g_start = row_start / 8, g_end = row_end / 8;
    const uint32_t kt_n = D / 8;
    const size_t grp_bytes = (size_t)kt_n * TILE_BYTES;
    const int pairs = (g_end - g_start) / 2;
    const bool pair_mode = (pairs > 0) && ((g_end - g_start) % 2 == 0) && (D == 2048);
    const int work_items = pair_mode ? pairs : (g_end - g_start);
    prefill_pool().run(work_items, [&](int64_t a, int64_t b, int) {
        const int g_lo = g_start + (pair_mode ? (int)(a * 2) : (int)a);
        const int g_hi = g_start + (pair_mode ? (int)(b * 2) : (int)b);
        if (o_bo && pair_mode) {
            o_bo->sync_range_from_device_exact((size_t)g_lo * 8 * D * sizeof(uint16_t),
                                               (size_t)(g_hi - g_lo) * 8 * D * sizeof(uint16_t));
        }
        for (int g = g_lo; g < g_hi; g++) {
            uint8_t* gd = x_bfp + (size_t)g * grp_bytes;
            const int row_base = g * 8;
            if (row_base + 8 <= r0 || row_base >= r0 + n) {
                std::memset(gd, 0, grp_bytes);
                continue;
            }
            float inv2[8];
            const uint16_t* rrow_p[8];
            uint16_t* xr_p[8];
            // Step 1: update the 8 residual rows and compute inv_rms for next_norm
            for (int r = 0; r < 8; r++) {
                const int row = row_base + r;
                if (row < r0 || row >= r0 + n) {
                    rrow_p[r] = nullptr; xr_p[r] = nullptr; inv2[r] = 0.0f;
                    continue;
                }
                const int t = row - r0;
                const uint16_t* orow = o_full + (size_t)row * D;
                uint16_t* rrow = res_rows + (size_t)t * res_stride;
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
            // Step 2: K-outer, r-inner packing from non-aliasing rrow_p[0..7] -> contiguous 144 B writes into gd
            __m512 vinv2[8];
            for (int r = 0; r < 8; r++) vinv2[r] = _mm512_set1_ps(inv2[r]);
            const bool full_valid = (row_base >= r0) && (row_base + 8 <= r0 + n);
            if (full_valid && !xr_opt) {
                for (uint32_t d = 0; d < D; d += 16) {
                    const __m512 nw = lfm3_cpu::bf16_to_f32_16(next_norm_w + d);
                    uint8_t* tile0 = gd + (size_t)(d / 8) * TILE_BYTES;
                    for (int r = 0; r < 8; r++) {
                        uint8_t* d0 = tile0 + (size_t)r * 9;
                        __m512 vb = lfm3_cpu::round_bf16_f32_16(
                            _mm512_mul_ps(_mm512_mul_ps(lfm3_cpu::bf16_to_f32_16(rrow_p[r] + d), vinv2[r]), nw));
                        pack16_f32(vb, d0, d0 + TILE_BYTES);
                    }
                }
            } else {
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
                                _mm512_mul_ps(_mm512_mul_ps(lfm3_cpu::bf16_to_f32_16(rrow_p[r] + d), vinv2[r]), nw));
                            if (xr_p[r]) lfm3_cpu::f32_to_bf16_16(xr_p[r] + d, vb);
                            pack16_f32(vb, d0, d0 + TILE_BYTES);
                        }
                    }
                }
            }
        }
        if (x_bo && pair_mode) {
            x_bo->sync_range_to_device_exact((size_t)g_lo * grp_bytes, (size_t)(g_hi - g_lo) * grp_bytes);
        }
    }, !(o_bo || x_bo), 2);
    if ((o_bo || x_bo) && pair_mode) std::atomic_thread_fence(std::memory_order_seq_cst);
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
    }, true, 4);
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

/// Fused 128-dim RMSNorm + RoPE in ZMM registers (single load, single store; bit-identical to rms_norm_vec + rope_head).
/// `partial_half`: when true (LFM3 full_attention, partial_rotary_factor=0.5), only dims 0..63 are rotated (dims 64..127 pass through).
template <bool PARTIAL_HALF = false>
inline void rms_norm_rope_128(uint16_t* dst, const uint16_t* src, const uint16_t* nw,
                              const float* cs, const float* sn, float eps) {
    __m512 x[8];
    __m512 s0 = _mm512_setzero_ps(), s1 = _mm512_setzero_ps();
    for (int i = 0; i < 8; i += 2) {
        x[i]     = lfm3_cpu::bf16_to_f32_16(src + i * 16);
        x[i + 1] = lfm3_cpu::bf16_to_f32_16(src + (i + 1) * 16);
        s0 = _mm512_fmadd_ps(x[i], x[i], s0);
        s1 = _mm512_fmadd_ps(x[i + 1], x[i + 1], s1);
    }
    const __m512 inv = _mm512_set1_ps(1.0f / std::sqrt(_mm512_reduce_add_ps(_mm512_add_ps(s0, s1)) * (1.0f / 128.0f) + eps));
    for (int i = 0; i < 8; i++) {
        x[i] = lfm3_cpu::round_bf16_f32_16(_mm512_mul_ps(_mm512_mul_ps(x[i], inv), lfm3_cpu::bf16_to_f32_16(nw + i * 16)));
    }
    if constexpr (PARTIAL_HALF) {
        // partial_rotary_factor == 0.5: dims 0..31 rotate with 64..95; dims 32..63 and 96..127 pass through (cos=1, sin=0)
        for (int i = 0; i < 2; i++) {
            const __m512 c = _mm512_loadu_ps(cs + i * 16);
            const __m512 s = _mm512_loadu_ps(sn + i * 16);
            const __m512 a = x[i], b = x[i + 4];
            lfm3_cpu::f32_to_bf16_16(dst + i * 16,       _mm512_fmsub_ps(a, c, _mm512_mul_ps(b, s)));
            lfm3_cpu::f32_to_bf16_16(dst + (i + 4) * 16, _mm512_fmadd_ps(b, c, _mm512_mul_ps(a, s)));
        }
        lfm3_cpu::f32_to_bf16_16(dst + 2 * 16, x[2]);
        lfm3_cpu::f32_to_bf16_16(dst + 3 * 16, x[3]);
        lfm3_cpu::f32_to_bf16_16(dst + 6 * 16, x[6]);
        lfm3_cpu::f32_to_bf16_16(dst + 7 * 16, x[7]);
    } else {
        for (int i = 0; i < 4; i++) {
            const __m512 c = _mm512_loadu_ps(cs + i * 16);
            const __m512 s = _mm512_loadu_ps(sn + i * 16);
            const __m512 a = x[i], b = x[i + 4];
            lfm3_cpu::f32_to_bf16_16(dst + i * 16,       _mm512_fmsub_ps(a, c, _mm512_mul_ps(b, s)));
            lfm3_cpu::f32_to_bf16_16(dst + (i + 4) * 16, _mm512_fmadd_ps(b, c, _mm512_mul_ps(a, s)));
        }
    }
}

/// Fast Q4_0 / Q4_1 host matmul on prefill_pool() (zero OpenMP spin, zero L2 dequant buffer for L==1).
inline void matmul_q4_pool(uint16_t* y, int ldy, const lfm3_cpu::qmat& W, const uint16_t* x, int ldx, int L) {
    const int K = W.cols;
    const int cbs = K / lfm3_cpu::QB_COLS;
    const int row_blocks = W.rows / lfm3_cpu::QB_ROWS;
    std::vector<float> xf((size_t)L * K);
    for (int l = 0; l < L; l++)
        for (int k = 0; k < K; k++) xf[(size_t)l * K + k] = lfm3_cpu::bf2f(x[(size_t)l * ldx + k]);

    if (L == 1) {
        const float* xr = xf.data();
        const bool is_signed = W.is_signed;
#if defined(__AVX512BF16__)
        // 16-entry bf16 LUT for exact uint4 0..15 -> bf16 conversion (VDPBF16PS is bit-exact for bf16 * uint4 -> fp32)
        alignas(64) uint16_t lut_arr[32];
        for (int i = 0; i < 16; i++) {
            float f = (float)i;
            uint32_t u; std::memcpy(&u, &f, 4);
            lut_arr[i] = (uint16_t)(u >> 16);
            lut_arr[i + 16] = lut_arr[i];
        }
        const __m512i bf_lut = _mm512_load_si512(lut_arr);
#endif
        prefill_pool().run(row_blocks, [&](int64_t rb0, int64_t rb1, int) {
            const __m128i nib = _mm_set1_epi8(0x0F);
            const __m512i v8 = _mm512_set1_epi32(8);
            for (int64_t rb = rb0; rb < rb1; rb++) {
                __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
                for (int cb = 0; cb < cbs; cb++) {
                    const uint8_t* blk = W.block((int)rb, cb);
                    const uint16_t* scale = reinterpret_cast<const uint16_t*>(blk);
                    const uint16_t* mins = scale + 8 * 32;
                    const uint8_t* qs = blk + 1024;
                    const float* xcb = xr + (size_t)cb * lfm3_cpu::QB_COLS;
#if defined(__AVX512BF16__)
                    const uint16_t* xbf = x + (size_t)cb * lfm3_cpu::QB_COLS;
#endif
                    if (!is_signed) {
                        for (int g = 0; g < 8; g++) {
                            __m512 s0 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(scale + g * 32))), 16));
                            __m512 s1 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(scale + g * 32 + 16))), 16));
                            __m512 z0 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(mins + g * 32))), 16));
                            __m512 z1 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(mins + g * 32 + 16))), 16));
                            __m512 qacc0 = _mm512_setzero_ps(), qacc1 = _mm512_setzero_ps();
                            float xsum = 0.0f;
                            const int c0 = g * lfm3_cpu::QB_GROUP;
                            const int c1 = c0 + lfm3_cpu::QB_GROUP;
                            for (int c = c0; c < c1; c += 2) {
                                xsum += xcb[c] + xcb[c + 1];
#if defined(__AVX512BF16__)
                                const uint32_t xpair = (uint32_t)xbf[c] | ((uint32_t)xbf[c + 1] << 16);
                                const __m512bh xvp = (__m512bh)_mm512_set1_epi32((int)xpair);
                                __m128i b0 = _mm_loadu_si128((const __m128i*)(qs + (size_t)c * 8));
                                __m128i lo0 = _mm_and_si128(b0, nib), hi0 = _mm_and_si128(_mm_srli_epi16(b0, 4), nib);
                                __m128i c0_0 = _mm_unpacklo_epi8(lo0, hi0), c1_0 = _mm_unpackhi_epi8(lo0, hi0);
                                __m256i p0 = _mm256_set_m128i(_mm_unpackhi_epi8(c0_0, c1_0), _mm_unpacklo_epi8(c0_0, c1_0));
                                qacc0 = _mm512_dpbf16_ps(qacc0, xvp, (__m512bh)_mm512_permutexvar_epi16(_mm512_cvtepu8_epi16(p0), bf_lut));
                                __m128i b1 = _mm_loadu_si128((const __m128i*)(qs + ((size_t)lfm3_cpu::QB_COLS + c) * 8));
                                __m128i lo1 = _mm_and_si128(b1, nib), hi1 = _mm_and_si128(_mm_srli_epi16(b1, 4), nib);
                                __m128i c0_1 = _mm_unpacklo_epi8(lo1, hi1), c1_1 = _mm_unpackhi_epi8(lo1, hi1);
                                __m256i p1 = _mm256_set_m128i(_mm_unpackhi_epi8(c0_1, c1_1), _mm_unpacklo_epi8(c0_1, c1_1));
                                qacc1 = _mm512_dpbf16_ps(qacc1, xvp, (__m512bh)_mm512_permutexvar_epi16(_mm512_cvtepu8_epi16(p1), bf_lut));
#else
                                const __m512 xv0 = _mm512_set1_ps(xcb[c]), xv1 = _mm512_set1_ps(xcb[c + 1]);
                                __m128i b0 = _mm_loadu_si128((const __m128i*)(qs + (size_t)c * 8));
                                __m128i lo0 = _mm_and_si128(b0, nib), hi0 = _mm_and_si128(_mm_srli_epi16(b0, 4), nib);
                                qacc0 = _mm512_fmadd_ps(xv0, _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_unpacklo_epi8(lo0, hi0))), qacc0);
                                qacc0 = _mm512_fmadd_ps(xv1, _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_unpackhi_epi8(lo0, hi0))), qacc0);
                                __m128i b1 = _mm_loadu_si128((const __m128i*)(qs + ((size_t)lfm3_cpu::QB_COLS + c) * 8));
                                __m128i lo1 = _mm_and_si128(b1, nib), hi1 = _mm_and_si128(_mm_srli_epi16(b1, 4), nib);
                                qacc1 = _mm512_fmadd_ps(xv0, _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_unpacklo_epi8(lo1, hi1))), qacc1);
                                qacc1 = _mm512_fmadd_ps(xv1, _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_unpackhi_epi8(lo1, hi1))), qacc1);
#endif
                            }
                            const __m512 vxsum = _mm512_set1_ps(xsum);
                            a0 = _mm512_fmadd_ps(qacc0, s0, _mm512_fmadd_ps(vxsum, z0, a0));
                            a1 = _mm512_fmadd_ps(qacc1, s1, _mm512_fmadd_ps(vxsum, z1, a1));
                        }
                    } else {
                        // Fast Q4_0 path (signed 4-bit, zero mins)
                        for (int g = 0; g < 8; g++) {
                            __m512 s0 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(scale + g * 32))), 16));
                            __m512 s1 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(scale + g * 32 + 16))), 16));
                            __m512 qacc0 = _mm512_setzero_ps(), qacc1 = _mm512_setzero_ps();
                            const int c0 = g * lfm3_cpu::QB_GROUP;
                            const int c1 = c0 + lfm3_cpu::QB_GROUP;
                            for (int c = c0; c < c1; c += 2) {
                                const __m512 xv0 = _mm512_set1_ps(xcb[c]), xv1 = _mm512_set1_ps(xcb[c + 1]);
                                __m128i b16_0 = _mm_loadu_si128((const __m128i*)(qs + (size_t)c * 8));
                                __m128i lo0 = _mm_and_si128(b16_0, nib), hi0 = _mm_and_si128(_mm_srli_epi16(b16_0, 4), nib);
                                __m512i q0a = _mm512_sub_epi32(_mm512_xor_si512(_mm512_cvtepu8_epi32(_mm_unpacklo_epi8(lo0, hi0)), v8), v8);
                                __m512i q0b = _mm512_sub_epi32(_mm512_xor_si512(_mm512_cvtepu8_epi32(_mm_unpackhi_epi8(lo0, hi0)), v8), v8);
                                qacc0 = _mm512_fmadd_ps(xv0, _mm512_cvtepi32_ps(q0a), qacc0);
                                qacc0 = _mm512_fmadd_ps(xv1, _mm512_cvtepi32_ps(q0b), qacc0);
                                __m128i b16_1 = _mm_loadu_si128((const __m128i*)(qs + ((size_t)lfm3_cpu::QB_COLS + c) * 8));
                                __m128i lo1 = _mm_and_si128(b16_1, nib), hi1 = _mm_and_si128(_mm_srli_epi16(b16_1, 4), nib);
                                __m512i q1a = _mm512_sub_epi32(_mm512_xor_si512(_mm512_cvtepu8_epi32(_mm_unpacklo_epi8(lo1, hi1)), v8), v8);
                                __m512i q1b = _mm512_sub_epi32(_mm512_xor_si512(_mm512_cvtepu8_epi32(_mm_unpackhi_epi8(lo1, hi1)), v8), v8);
                                qacc1 = _mm512_fmadd_ps(xv0, _mm512_cvtepi32_ps(q1a), qacc1);
                                qacc1 = _mm512_fmadd_ps(xv1, _mm512_cvtepi32_ps(q1b), qacc1);
                            }
                            a0 = _mm512_fmadd_ps(qacc0, s0, a0);
                            a1 = _mm512_fmadd_ps(qacc1, s1, a1);
                        }
                    }
                }
                lfm3_cpu::f32_to_bf16_16(y + rb * 32, a0);
                lfm3_cpu::f32_to_bf16_16(y + rb * 32 + 16, a1);
            }
        }, true);
        return;
    }

        if (L <= 8) {
            // Fast in-register path for small L (e.g. L=7 last_layer_tail): zero 256 KB dst allocation/traffic!
            const bool is_signed = W.is_signed;
            prefill_pool().run(row_blocks, [&](int64_t rb0, int64_t rb1, int) {
                const __m128i nib = _mm_set1_epi8(0x0F);
                const __m512i v8 = _mm512_set1_epi32(8);
                for (int64_t rb = rb0; rb < rb1; rb++) {
                    __m512 a0[8], a1[8];
                    for (int l = 0; l < L; l++) { a0[l] = _mm512_setzero_ps(); a1[l] = _mm512_setzero_ps(); }
                    for (int cb = 0; cb < cbs; cb++) {
                        const uint8_t* blk = W.block((int)rb, cb);
                        const uint16_t* scale = reinterpret_cast<const uint16_t*>(blk);
                        const uint16_t* mins = scale + 8 * 32;
                        const uint8_t* qs = blk + 1024;
                        for (int g = 0; g < 8; g++) {
                            __m512 s0 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(scale + g * 32))), 16));
                            __m512 s1 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(scale + g * 32 + 16))), 16));
                            __m512 z0 = is_signed ? _mm512_setzero_ps() : _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(mins + g * 32))), 16));
                            __m512 z1 = is_signed ? _mm512_setzero_ps() : _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(mins + g * 32 + 16))), 16));
                            __m512 q0[8], q1[8];
                            float xsum[8];
                            for (int l = 0; l < L; l++) { q0[l] = _mm512_setzero_ps(); q1[l] = _mm512_setzero_ps(); xsum[l] = 0.0f; }
                            const int c0 = g * lfm3_cpu::QB_GROUP;
                            const int c1 = c0 + lfm3_cpu::QB_GROUP;
                            for (int c = c0; c < c1; c++) {
                                __m128i b8_0 = _mm_loadl_epi64((const __m128i*)(qs + (size_t)c * 8));
                                __m512i iq0 = _mm512_cvtepu8_epi32(_mm_unpacklo_epi8(_mm_and_si128(b8_0, nib), _mm_and_si128(_mm_srli_epi16(b8_0, 4), nib)));
                                if (is_signed) iq0 = _mm512_sub_epi32(_mm512_xor_si512(iq0, v8), v8);
                                __m512 fq0 = _mm512_cvtepi32_ps(iq0);
                                __m128i b8_1 = _mm_loadl_epi64((const __m128i*)(qs + ((size_t)lfm3_cpu::QB_COLS + c) * 8));
                                __m512i iq1 = _mm512_cvtepu8_epi32(_mm_unpacklo_epi8(_mm_and_si128(b8_1, nib), _mm_and_si128(_mm_srli_epi16(b8_1, 4), nib)));
                                if (is_signed) iq1 = _mm512_sub_epi32(_mm512_xor_si512(iq1, v8), v8);
                                __m512 fq1 = _mm512_cvtepi32_ps(iq1);
                                const int kidx = cb * lfm3_cpu::QB_COLS + c;
                                for (int l = 0; l < L; l++) {
                                    const float xs = xf[(size_t)l * K + kidx];
                                    xsum[l] += xs;
                                    const __m512 xv = _mm512_set1_ps(xs);
                                    q0[l] = _mm512_fmadd_ps(xv, fq0, q0[l]);
                                    q1[l] = _mm512_fmadd_ps(xv, fq1, q1[l]);
                                }
                            }
                            for (int l = 0; l < L; l++) {
                                if (is_signed) {
                                    a0[l] = _mm512_fmadd_ps(q0[l], s0, a0[l]);
                                    a1[l] = _mm512_fmadd_ps(q1[l], s1, a1[l]);
                                } else {
                                    const __m512 vx = _mm512_set1_ps(xsum[l]);
                                    a0[l] = _mm512_fmadd_ps(q0[l], s0, _mm512_fmadd_ps(vx, z0, a0[l]));
                                    a1[l] = _mm512_fmadd_ps(q1[l], s1, _mm512_fmadd_ps(vx, z1, a1[l]));
                                }
                            }
                        }
                    }
                    for (int l = 0; l < L; l++) {
                        lfm3_cpu::f32_to_bf16_16(y + (size_t)l * ldy + rb * 32, a0[l]);
                        lfm3_cpu::f32_to_bf16_16(y + (size_t)l * ldy + rb * 32 + 16, a1[l]);
                    }
                }
            }, true);
            return;
        }
        prefill_pool().run(row_blocks, [&](int64_t rb0, int64_t rb1, int) {
        std::vector<float> dst((size_t)K * lfm3_cpu::QB_ROWS + 16);
        for (int64_t rb = rb0; rb < rb1; rb++) {
            lfm3_cpu::dequant_block_row(dst.data(), W, (int)rb);
            int l = 0;
            for (; l + 4 <= L; l += 4) {
                __m512 a0[4], a1[4];
                for (int j = 0; j < 4; j++) { a0[j] = _mm512_setzero_ps(); a1[j] = _mm512_setzero_ps(); }
                const float* xr[4];
                for (int j = 0; j < 4; j++) xr[j] = &xf[(size_t)(l + j) * K];
                for (int k = 0; k < K; k++) {
                    const __m512 w0 = _mm512_loadu_ps(&dst[(size_t)k * lfm3_cpu::QB_ROWS]);
                    const __m512 w1 = _mm512_loadu_ps(&dst[(size_t)k * lfm3_cpu::QB_ROWS + 16]);
                    for (int j = 0; j < 4; j++) {
                        const __m512 xv = _mm512_set1_ps(xr[j][k]);
                        a0[j] = _mm512_fmadd_ps(xv, w0, a0[j]);
                        a1[j] = _mm512_fmadd_ps(xv, w1, a1[j]);
                    }
                }
                for (int j = 0; j < 4; j++) {
                    lfm3_cpu::f32_to_bf16_16(y + (size_t)(l + j) * ldy + rb * 32, a0[j]);
                    lfm3_cpu::f32_to_bf16_16(y + (size_t)(l + j) * ldy + rb * 32 + 16, a1[j]);
                }
            }
            for (; l < L; l++) {
                __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
                const float* xr = &xf[(size_t)l * K];
                for (int k = 0; k < K; k++) {
                    const __m512 xv = _mm512_set1_ps(xr[k]);
                    a0 = _mm512_fmadd_ps(xv, _mm512_loadu_ps(&dst[(size_t)k * lfm3_cpu::QB_ROWS]), a0);
                    a1 = _mm512_fmadd_ps(xv, _mm512_loadu_ps(&dst[(size_t)k * lfm3_cpu::QB_ROWS + 16]), a1);
                }
                lfm3_cpu::f32_to_bf16_16(y + (size_t)l * ldy + rb * 32, a0);
                lfm3_cpu::f32_to_bf16_16(y + (size_t)l * ldy + rb * 32 + 16, a1);
            }
        }
    }, true, 4);
}

/// Prepend a pure-TXN switch binary (`prefix`, zero control packets) directly onto `dst`'s XAie TXN stream.
/// Eliminates a separate XRT kernel launch and runlist entry when switching mm <-> mm_glu.
inline void prepend_txn(npu_sequence* dst, const std::vector<uint32_t>& prefix) {
    dst->prepend_raw_txn(prefix);
}

/// Generate NPU instruction sequence for SHARE_Q4_0 (rows % 512 == 0, Din % 256 == 0, Dout % 1024 == 0).
/// `scratch_byte_off`: optional byte offset of the 92 KB act==5 scratch tail (0 = immediately after rows).
/// `rn_outer`: loop N-rounds outer (keeps each 1024-col weight slab warm in L3/MALL across M-rounds; best for down_proj).
inline void gen_seq(npu_sequence* seq, uint32_t rows, uint32_t Din, uint32_t Dout,
                    size_t w_offset, size_t y_offset, int act, size_t x_offset = 0,
                    uint32_t y_pitch = 0, bool x_hid = false, size_t scratch_byte_off = 0,
                    bool rn_outer = false, bool write_rtp = true) {
    static constexpr npu_tiles IT[8] = {IT0, IT1, IT2, IT3, IT4, IT5, IT6, IT7};
    const bool glu = act == 3 || act == 5 || act == 7;
    const bool compact_glu = act == 5 || act == 7;
    assert(rows % ROUND_M == 0 && Din % K_SLICE == 0 && Dout % ROUND_N == 0);
    assert(act == 0 || act == 1 || act == 3 || act == 5 || act == 7);
    assert(!x_hid || Din / K_SLICE <= 64);
    if (y_pitch == 0) y_pitch = Dout;
    assert(w_offset % 4 == 0 && x_offset % 4 == 0 && y_offset % 2 == 0);

    const uint32_t slices = Din / K_SLICE;
    const uint32_t pair_words = 2 * QW_BLOCK_WORDS;   // 2560 words (8 x 320 for shim BD dim <= 1023)
    const uint32_t pair_all_k = slices * pair_words;
    const uint32_t x_row8_words = Din / 8 * TILE_BYTES / 4;

    seq->clear_cmds();
    if (write_rtp) {
        for (int row = 2; row < 6; row++)
            for (uint32_t col = 0; col < 8; col++) {
                seq->rtp_write(get_tile(row, col), K_DIV_K_ADDR, slices);
                seq->rtp_write(get_tile(row, col), ACT_ADDR, act);
            }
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

    const uint32_t rounds_m = rows / ROUND_M, rounds_n = Dout / ROUND_N;
    if (rn_outer) {
        for (uint32_t rn = 0; rn < rounds_n; rn++) {
            for (uint32_t rm = 0; rm < rounds_m; rm++) {
                if (glu)
                    emit(rm, [&](uint32_t c) { return 16 * rn + c; }, 8, [&](uint32_t c) { return ROUND_N * rn + 512 * (c / 4); });
                else
                    emit(rm, [&](uint32_t c) { return 16 * rn + 2 * c; }, 1, [&](uint32_t c) { return ROUND_N * rn + 512 * (c / 4); });
            }
        }
    } else {
        for (uint32_t rm = 0; rm < rounds_m; rm++) {
            for (uint32_t rn = 0; rn < rounds_n; rn++) {
                if (glu)
                    emit(rm, [&](uint32_t c) { return 16 * rn + c; }, 8, [&](uint32_t c) { return ROUND_N * rn + 512 * (c / 4); });
                else
                    emit(rm, [&](uint32_t c) { return 16 * rn + 2 * c; }, 1, [&](uint32_t c) { return ROUND_N * rn + 512 * (c / 4); });
            }
        }
    }
    for (uint32_t c = 0; c < 8; c++) {
        seq->npu_dma_wait(IT[c], S2MM, it_channel_0);
        if (act == 5) seq->npu_dma_wait(IT[c], S2MM, it_channel_0);
    }
    seq->cmds2seq();
}

}  // namespace lfm3_acc16
