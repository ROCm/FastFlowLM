// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#pragma once
/// \file gemma4e_acc16.hpp
/// \brief Host side of dequant_mm_bfp16_acc16_512x1024 (MODEL_TYPE=SHARE_Q4_1) for Gemma4e prefill.
///
/// Reads Gemma4e's existing Q4_1 weight buffers (5120 B per 32x256 block, pair-interleaved vblocks=2, and 512-row
/// [up | gate] slabs for FFN) with zero weight layout changes. Supports plain projections (act=0, including
/// Dout % 1024 == 512 when Dout >= 1536) and fused GELU-GLU into compact bfp16 hidden tiles (act=5 / act=7 ->
/// x_hid=true for down_proj).

#include <immintrin.h>
#if defined(_MSC_VER) && !defined(__clang__)
#include <intrin.h>
#endif

#include <algorithm>
#include <atomic>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

#include "npu_utils/npu_utils.hpp"
#include "gemma4e_npu_def.hpp"

#if defined(_MSC_VER) && !defined(__clang__)
#define GEMMA4E_ACC16_AVX512
#define GEMMA4E_ACC16_AVX512BF16
inline bool gemma4e_acc16_has_avx512() {
    int r[4];
    __cpuid(r, 0);
    if (r[0] < 7) return false;
    __cpuid(r, 1);
    if (!(r[2] & (1 << 27))) return false;
    if ((_xgetbv(0) & 0xE6) != 0xE6) return false;
    __cpuidex(r, 7, 0);
    return (r[1] & (1 << 16)) && (r[1] & (1 << 30)) && (r[1] & (1 << 31));  // F, BW, VL
}
inline bool gemma4e_acc16_has_avx512bf16() {
    if (!gemma4e_acc16_has_avx512()) return false;
    int r[4];
    __cpuidex(r, 7, 1);
    return (r[0] & (1 << 5)) != 0;  // AVX512_BF16
}
#else
#define GEMMA4E_ACC16_AVX512     __attribute__((target("avx512f,avx512bw,avx512vl")))
#define GEMMA4E_ACC16_AVX512BF16 __attribute__((target("avx512f,avx512bw,avx512vl,avx512bf16")))
inline bool gemma4e_acc16_has_avx512() {
    return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") && __builtin_cpu_supports("avx512vl");
}
inline bool gemma4e_acc16_has_avx512bf16() {
    return gemma4e_acc16_has_avx512() && __builtin_cpu_supports("avx512bf16");
}
#endif

namespace gemma4e_acc16 {

// RTP addresses (check_rtp.py verified: identical across all 32 cores)
static constexpr uint32_t K_DIV_K_ADDR = 5376;   // Din / 256
static constexpr uint32_t ACT_ADDR     = 5440;   // 0 none, 2 gelu, 5 GLU -> compact bfp16 x, 7 zero-drain GLU

static constexpr uint32_t ROUND_M = 512, ROUND_N = 1024, K_SLICE = 256;
static constexpr uint32_t TILE_BYTES = 72;
static constexpr uint32_t QW_BLOCK_BYTES = 5120;
static constexpr uint32_t QW_BLOCK_WORDS = QW_BLOCK_BYTES / 4;  // 1280

// Lockstep with dequant_mm_bfp16_acc16_512x1024 SHARE compact act == 5 / 7 layout
static constexpr uint32_t HID_REGION_BYTES_S  = 72 * 1024;
static constexpr uint32_t HID_SCRATCH_WORDS_S = 23552;
static constexpr uint32_t W16_HALF_BYTES      = 4 * 16 * 4 * TILE_BYTES + 128 * 2;  // 18688

inline size_t w16_bytes(uint32_t Din, uint32_t Dout) {
    return (size_t)(Dout / 128) * (Din / K_SLICE) * 2 * W16_HALF_BYTES;
}

static constexpr int PACK_THREADS = 8;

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
                const int max_sp = prefill_active.load(std::memory_order_relaxed) ? 80000 : 2000;
                for (int sp = 0; sp < max_sp; sp++) {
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
                    const int64_t rem  = work_n % work_active;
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
    int64_t work_n = 0, work_chunk = 1;
    int work_active = 1;
    bool work_dynamic = false;
    std::function<void(int64_t, int64_t, int)> work_fn;
};

inline host_pool& prefill_pool() {
    static host_pool p([] {
        if (const char* e = std::getenv("FLM_GEMMA4E_THREADS")) {
            int n = std::atoi(e);
            if (n >= 1 && n <= 64) return n;
        }
        int hw = (int)std::thread::hardware_concurrency();
        return std::clamp(hw > 0 ? hw : 8, 1, 16);
    }());
    return p;
}

inline size_t x_bytes(size_t rows, uint32_t Din) { return rows * Din / 8 * 9; }

inline size_t hid_bytes_s(size_t rows, uint32_t channels) {
    return (rows / 256) * (channels / K_SLICE) * HID_REGION_BYTES_S + (size_t)HID_SCRATCH_WORDS_S * 4;
}

/// Scalar reference: pack 8 fp32 values into one 9-byte bfp16ebs8 block (round-to-nearest-even, saturating).
inline void pack8_f32_scalar(const float* v, uint8_t* b) {
    uint32_t e = 0;
    for (int i = 0; i < 8; i++) {
        uint32_t u;
        std::memcpy(&u, &v[i], 4);
        e = std::max(e, (u >> 23) & 0xFFu);
    }
    if (e < 6) {
        std::memset(b, 0, 9);
        return;
    }
    const float scale = std::ldexp(1.0f, 133 - (int)e);
    b[0] = (uint8_t)e;
    for (int i = 0; i < 8; i++) {
        const float q = std::nearbyint(v[i] * scale);
        b[1 + i] = (uint8_t)(int8_t)std::clamp(q, -128.0f, 127.0f);
    }
}

/// AVX-512: pack 16 fp32 values into two 9-byte bfp16ebs8 blocks.
GEMMA4E_ACC16_AVX512
inline void pack16_f32(__m512 vf, uint8_t* d0, uint8_t* d1) {
    const __m512i e_min  = _mm512_set1_epi32(6);
    const __m512i e_mask = _mm512_set1_epi32(0xFF);
    const __m512i bias   = _mm512_set1_epi32(260);
    const __m512i u = _mm512_castps_si512(vf);
    __m512i e = _mm512_and_si512(_mm512_srli_epi32(u, 23), e_mask);
    e = _mm512_max_epu32(e, _mm512_shuffle_epi32(e, _MM_PERM_CDAB));
    e = _mm512_max_epu32(e, _mm512_shuffle_epi32(e, _MM_PERM_BADC));
    e = _mm512_max_epu32(e, _mm512_shuffle_i32x4(e, e, _MM_SHUFFLE(2, 3, 0, 1)));
    const __mmask16 live = _mm512_cmpge_epu32_mask(e, e_min);
    const __m512 scale = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_sub_epi32(bias, e), 23));
    const __m512i q = _mm512_cvt_roundps_epi32(
        _mm512_mul_ps(vf, scale), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m128i mv = _mm512_maskz_cvtsepi32_epi8(live, q);
    const __m512i em = _mm512_maskz_mov_epi32(live, e);
    d0[0] = (uint8_t)_mm_cvtsi128_si32(_mm512_castsi512_si128(em));
    const uint64_t m0 = (uint64_t)_mm_cvtsi128_si64(mv);
    std::memcpy(d0 + 1, &m0, 8);
    d1[0] = (uint8_t)_mm_cvtsi128_si32(_mm512_extracti32x4_epi32(em, 2));
    const uint64_t m1 = (uint64_t)_mm_extract_epi64(mv, 1);
    std::memcpy(d1 + 1, &m1, 8);
}

GEMMA4E_ACC16_AVX512
inline void pack_row_bf16_avx512(uint8_t* grp_dst, int r, const uint16_t* src, uint32_t Din) {
    const uint32_t kt_n = Din / 8;
    uint8_t* d = grp_dst + (size_t)r * 9;
    for (uint32_t kt = 0; kt < kt_n; kt += 2, src += 16, d += 2 * TILE_BYTES) {
        __m256i v16 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src));
        __m512 vf = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(v16), 16));
        pack16_f32(vf, d, d + TILE_BYTES);
    }
}

/// Pack rows [row_lo, row_hi) (both multiples of 8) of bf16 [rows, Din] into acc16 bfp16 x tiles.
/// Rows outside [row_begin, row_end) are zeroed.
inline void pack_x_bf16_range(uint8_t* dst, const uint16_t* src, int row_lo, int row_hi, int row_begin, int row_end, uint32_t Din,
                              buffer<bf16>* src_bo = nullptr, buffer<uint8_t>* dst_bo = nullptr) {
    assert(row_lo % 8 == 0 && row_hi % 8 == 0 && Din % 16 == 0);
    static const bool has_avx512 = gemma4e_acc16_has_avx512();
    const int g_base = row_lo / 8;
    const int n_groups = (row_hi - row_lo) / 8;
    const uint32_t kt_n = Din / 8;
    const size_t grp_bytes = (size_t)kt_n * TILE_BYTES;
    const bool use_sync = (src_bo != nullptr || dst_bo != nullptr);
    // Smallest power-of-2 group count that makes both bf16 (8*Din*2) and bfp16 (grp_bytes) exact 4 KB multiples!
    int unit_g = 1;
    if (use_sync) {
        while (unit_g < 8 && (((size_t)unit_g * grp_bytes) % 4096 != 0 || ((size_t)unit_g * 8 * Din * sizeof(bf16)) % 4096 != 0))
            unit_g *= 2;
        if (n_groups % unit_g != 0) unit_g = 1;
    }
    const int n_units = n_groups / unit_g;

    prefill_pool().run(n_units, [&](int64_t a, int64_t b, int) {
        const int64_t g0 = g_base + a * unit_g, g1 = g_base + b * unit_g;
        if (src_bo) {
            const size_t off = (size_t)g0 * 8 * Din * sizeof(bf16);
            const size_t len = (size_t)(g1 - g0) * 8 * Din * sizeof(bf16);
            if (len > 0) src_bo->sync_range_from_device_exact(off, len);
        }
        for (int64_t g = g0; g < g1; g++) {
            uint8_t* gd = dst + (size_t)g * grp_bytes;
            const int row_base = (int)g * 8;
            if (row_base + 8 <= row_begin || row_base >= row_end) {
                std::memset(gd, 0, grp_bytes);
                continue;
            }
            for (int r = 0; r < 8; r++) {
                const int row = row_base + r;
                if (row < row_begin || row >= row_end) {
                    uint8_t* d = gd + (size_t)r * 9;
                    for (uint32_t kt = 0; kt < kt_n; kt++, d += TILE_BYTES) std::memset(d, 0, 9);
                } else if (has_avx512) {
                    pack_row_bf16_avx512(gd, r, src + (size_t)row * Din, Din);
                } else {
                    const uint16_t* sr = src + (size_t)row * Din;
                    uint8_t* d = gd + (size_t)r * 9;
                    for (uint32_t kt = 0; kt < kt_n; kt++, d += TILE_BYTES) {
                        float v[8];
                        for (int i = 0; i < 8; i++) {
                            uint32_t u = (uint32_t)sr[kt * 8 + i] << 16;
                            std::memcpy(&v[i], &u, 4);
                        }
                        pack8_f32_scalar(v, d);
                    }
                }
            }
        }
        if (dst_bo) {
            const size_t off = (size_t)g0 * grp_bytes;
            const size_t len = (size_t)(g1 - g0) * grp_bytes;
            if (len > 0) dst_bo->sync_range_to_device_exact(off, len);
        }
    }, !use_sync, 4);
}

inline void pack_x_bf16(uint8_t* dst, const uint16_t* src, int rows, int row_begin, int row_end, uint32_t Din,
                        buffer<bf16>* src_bo = nullptr, buffer<uint8_t>* dst_bo = nullptr) {
    pack_x_bf16_range(dst, src, 0, rows, row_begin, row_end, Din, src_bo, dst_bo);
}

GEMMA4E_ACC16_AVX512
inline __m512 bf16_to_f32_16(const uint16_t* p) {
    return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)p)), 16));
}

GEMMA4E_ACC16_AVX512
inline __m256i f32_to_bf16_16_rn(__m512 v) {
    // Match stock f32o_bf16_512 (truncation) so fused host norms stay bit-identical to stock.
    return _mm512_cvtepi32_epi16(_mm512_srli_epi32(_mm512_castps_si512(v), 16));
}

GEMMA4E_ACC16_AVX512
inline __m512 round_bf16_f32_16(__m512 v) {
    return _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(v), _mm512_set1_epi32((int)0xFFFF0000u)));
}

/// Fused RMSNorm + K-tiled contiguous bfp16 x packing: residual_buffer -> acc16->x_hidden (no hidden_state_buffer write).
GEMMA4E_ACC16_AVX512
inline void rms_norm_pack_x_avx512(
    uint8_t* x_bfp, const uint16_t* res, const uint16_t* nw,
    int L_padded, int r0, int n, uint32_t D
) {
    const uint32_t groups = (uint32_t)L_padded / 8;
    const size_t grp_bytes = (size_t)(D / 8) * TILE_BYTES;
    const float inv_D = 1.0f / (float)D;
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
            for (int r = 0; r < 8; r++) {
                const int row = row_base + r;
                if (row < r0 || row >= r0 + n) { src_p[r] = nullptr; inv_rms[r] = 0.0f; }
                else {
                    const uint16_t* s = res + (size_t)row * D;
                    src_p[r] = s;
                    __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
                    for (uint32_t d = 0; d < D; d += 32) {
                        __m512 v0 = bf16_to_f32_16(s + d), v1 = bf16_to_f32_16(s + d + 16);
                        a0 = _mm512_fmadd_ps(v0, v0, a0);
                        a1 = _mm512_fmadd_ps(v1, v1, a1);
                    }
                    inv_rms[r] = 1.0f / std::sqrt(_mm512_reduce_add_ps(_mm512_add_ps(a0, a1)) * inv_D + 1e-6f);
                }
            }
            for (uint32_t d = 0; d < D; d += 16) {
                const __m512 wv = bf16_to_f32_16(nw + d);
                uint8_t* t0 = gd + (size_t)(d / 8) * TILE_BYTES;
                for (int r = 0; r < 8; r++) {
                    uint8_t* d0 = t0 + (size_t)r * 9;
                    if (!src_p[r]) { std::memset(d0, 0, 9); std::memset(d0 + TILE_BYTES, 0, 9); }
                    else {
                        __m512 vb = round_bf16_f32_16(_mm512_mul_ps(_mm512_mul_ps(wv, bf16_to_f32_16(src_p[r] + d)), _mm512_set1_ps(inv_rms[r])));
                        pack16_f32(vb, d0, d0 + TILE_BYTES);
                    }
                }
            }
        }
    }, true, 4);
}

/// Range variant of post_res_norm_pack_x_avx512 for rows [row_lo, row_hi) (both multiples of 8).
GEMMA4E_ACC16_AVX512
inline void post_res_norm_pack_x_range_avx512(
    uint8_t* x_bfp, uint16_t* res, const uint16_t* o,
    const uint16_t* post_nw, const uint16_t* next_nw,
    int row_lo, int row_hi, int r0, int n, uint32_t D,
    buffer<bf16>* o_bo = nullptr, buffer<uint8_t>* x_bo = nullptr
) {
    const int g_base = row_lo / 8;
    const int n_groups = (row_hi - row_lo) / 8;
    const size_t grp_bytes = (size_t)(D / 8) * TILE_BYTES;
    const float inv_D = 1.0f / (float)D;
    const bool use_sync = (o_bo != nullptr || x_bo != nullptr);
    const int unit_g = (use_sync && (n_groups % 8 == 0)) ? 8 : 1;
    const int n_units = n_groups / unit_g;
    prefill_pool().run(n_units, [&](int64_t a, int64_t b, int) {
        const int64_t g0 = g_base + a * unit_g, g1 = g_base + b * unit_g;
        if (o_bo) {
            o_bo->sync_range_from_device_exact((size_t)g0 * 8 * D * sizeof(bf16),
                                               (size_t)(g1 - g0) * 8 * D * sizeof(bf16));
        }
        for (int64_t g = g0; g < g1; g++) {
            uint8_t* gd = x_bfp + (size_t)g * grp_bytes;
            const int row_base = (int)g * 8;
            if (row_base + 8 <= r0 || row_base >= r0 + n) {
                std::memset(gd, 0, grp_bytes);
                continue;
            }
            float inv2[8];
            uint16_t* res_p[8];
            for (int r = 0; r < 8; r++) {
                const int row = row_base + r;
                if (row < r0 || row >= r0 + n) { res_p[r] = nullptr; inv2[r] = 0.0f; continue; }
                const uint16_t* orow = o + (size_t)row * D;
                uint16_t* rrow = res + (size_t)row * D;
                res_p[r] = rrow;
                __m512 s0 = _mm512_setzero_ps(), s1 = _mm512_setzero_ps();
                for (uint32_t d = 0; d < D; d += 32) {
                    __m512 v0 = bf16_to_f32_16(orow + d), v1 = bf16_to_f32_16(orow + d + 16);
                    s0 = _mm512_fmadd_ps(v0, v0, s0);
                    s1 = _mm512_fmadd_ps(v1, v1, s1);
                }
                const __m512 inv1 = _mm512_set1_ps(1.0f / std::sqrt(_mm512_reduce_add_ps(_mm512_add_ps(s0, s1)) * inv_D + 1e-6f));
                __m512 t0 = _mm512_setzero_ps(), t1 = _mm512_setzero_ps();
                for (uint32_t d = 0; d < D; d += 32) {
                    __m512 n0 = round_bf16_f32_16(_mm512_mul_ps(_mm512_mul_ps(bf16_to_f32_16(post_nw + d), bf16_to_f32_16(orow + d)), inv1));
                    __m512 n1 = round_bf16_f32_16(_mm512_mul_ps(_mm512_mul_ps(bf16_to_f32_16(post_nw + d + 16), bf16_to_f32_16(orow + d + 16)), inv1));
                    __m512 u0 = round_bf16_f32_16(_mm512_add_ps(n0, bf16_to_f32_16(rrow + d)));
                    __m512 u1 = round_bf16_f32_16(_mm512_add_ps(n1, bf16_to_f32_16(rrow + d + 16)));
                    _mm256_storeu_si256((__m256i*)(rrow + d),      f32_to_bf16_16_rn(u0));
                    _mm256_storeu_si256((__m256i*)(rrow + d + 16), f32_to_bf16_16_rn(u1));
                    t0 = _mm512_fmadd_ps(u0, u0, t0);
                    t1 = _mm512_fmadd_ps(u1, u1, t1);
                }
                inv2[r] = 1.0f / std::sqrt(_mm512_reduce_add_ps(_mm512_add_ps(t0, t1)) * inv_D + 1e-6f);
            }
            for (uint32_t d = 0; d < D; d += 16) {
                const __m512 wv = bf16_to_f32_16(next_nw + d);
                uint8_t* tile0 = gd + (size_t)(d / 8) * TILE_BYTES;
                for (int r = 0; r < 8; r++) {
                    uint8_t* d0 = tile0 + (size_t)r * 9;
                    if (!res_p[r]) { std::memset(d0, 0, 9); std::memset(d0 + TILE_BYTES, 0, 9); }
                    else {
                        __m512 vb = round_bf16_f32_16(_mm512_mul_ps(_mm512_mul_ps(wv, bf16_to_f32_16(res_p[r] + d)), _mm512_set1_ps(inv2[r])));
                        pack16_f32(vb, d0, d0 + TILE_BYTES);
                    }
                }
            }
        }
        if (x_bo) {
            x_bo->sync_range_to_device_exact((size_t)g0 * grp_bytes, (size_t)(g1 - g0) * grp_bytes);
        }
    }, !use_sync, 4);
}

inline void post_res_norm_pack_x_avx512(
    uint8_t* x_bfp, uint16_t* res, const uint16_t* o,
    const uint16_t* post_nw, const uint16_t* next_nw,
    int L_padded, int r0, int n, uint32_t D,
    buffer<bf16>* o_bo = nullptr, buffer<uint8_t>* x_bo = nullptr
) {
    post_res_norm_pack_x_range_avx512(x_bfp, res, o, post_nw, next_nw, 0, L_padded, r0, n, D, o_bo, x_bo);
}

/// Fused post_ffn_norm(h) + residual_add -> updates res AND writes h (for PLI gate input) in one pass.
/// When `h_bo` is passed, each worker syncs its own disjoint rows from device before and to device after.
GEMMA4E_ACC16_AVX512
inline void post_res_copy_avx512(
    uint16_t* h, uint16_t* res, const uint16_t* post_nw, int r0, int n, uint32_t D,
    buffer<bf16>* h_bo = nullptr
) {
    const float inv_D = 1.0f / (float)D;
    // Chunk by 8 rows (exact 4 KB multiple for all D % 256 == 0) so per-thread BO syncs never share a page!
    const int row_start = (r0 / 8) * 8;
    const int row_end   = ((r0 + n + 7) / 8) * 8;
    const int n_chunks  = (row_end - row_start) / 8;
    prefill_pool().run(n_chunks, [&](int64_t c0, int64_t c1, int) {
        const int ra = row_start + (int)c0 * 8;
        const int rb = row_start + (int)c1 * 8;
        if (h_bo) {
            h_bo->sync_range_from_device_exact((size_t)ra * D * sizeof(bf16), (size_t)(rb - ra) * D * sizeof(bf16));
        }
        const int lo = std::max(ra, r0), hi = std::min(rb, r0 + n);
        for (int row = lo; row < hi; row++) {
            uint16_t* hrow = h + (size_t)row * D;
            uint16_t* rrow = res + (size_t)row * D;
            __m512 s0 = _mm512_setzero_ps(), s1 = _mm512_setzero_ps();
            for (uint32_t d = 0; d < D; d += 32) {
                __m512 v0 = bf16_to_f32_16(hrow + d), v1 = bf16_to_f32_16(hrow + d + 16);
                s0 = _mm512_fmadd_ps(v0, v0, s0);
                s1 = _mm512_fmadd_ps(v1, v1, s1);
            }
            const __m512 inv = _mm512_set1_ps(1.0f / std::sqrt(_mm512_reduce_add_ps(_mm512_add_ps(s0, s1)) * inv_D + 1e-6f));
            for (uint32_t d = 0; d < D; d += 32) {
                __m512 n0 = round_bf16_f32_16(_mm512_mul_ps(_mm512_mul_ps(bf16_to_f32_16(post_nw + d), bf16_to_f32_16(hrow + d)), inv));
                __m512 n1 = round_bf16_f32_16(_mm512_mul_ps(_mm512_mul_ps(bf16_to_f32_16(post_nw + d + 16), bf16_to_f32_16(hrow + d + 16)), inv));
                __m256i u0 = f32_to_bf16_16_rn(_mm512_add_ps(n0, bf16_to_f32_16(rrow + d)));
                __m256i u1 = f32_to_bf16_16_rn(_mm512_add_ps(n1, bf16_to_f32_16(rrow + d + 16)));
                _mm256_storeu_si256((__m256i*)(rrow + d),      u0);
                _mm256_storeu_si256((__m256i*)(rrow + d + 16), u1);
                _mm256_storeu_si256((__m256i*)(hrow + d),      u0);
                _mm256_storeu_si256((__m256i*)(hrow + d + 16), u1);
            }
        }
        if (h_bo) {
            h_bo->sync_range_to_device_exact((size_t)ra * D * sizeof(bf16), (size_t)(rb - ra) * D * sizeof(bf16));
        }
    }, h_bo == nullptr, 2);
}

/// Fused pli_pre_pass host epilogue: scale(1/sqrt(D)) + rms_norm(PLI_D) + residual_add(pli_embed) + scale(1/sqrt(2)).
GEMMA4E_ACC16_AVX512
inline void pli_pre_epilogue_avx512(
    uint16_t* pli_embed, const uint16_t* pli_down, const uint16_t* pli_norm_w,
    int r0, int n, uint32_t D, uint32_t PLI_D, uint32_t num_layers, uint32_t pli_down_ld = 0
) {
    const uint32_t total_d = num_layers * PLI_D;
    const uint32_t down_ld = pli_down_ld ? pli_down_ld : total_d;
    const __m512 inv_sqrt_d = _mm512_set1_ps(1.0f / std::sqrt((float)D));
    const __m512 inv_sqrt_2 = _mm512_set1_ps(1.0f / std::sqrt(2.0f));
    const float inv_pli = 1.0f / (float)PLI_D;
    prefill_pool().run(n, [&](int64_t a, int64_t b, int) {
        for (int64_t i = a; i < b; i++) {
            const int row = r0 + (int)i;
            const uint16_t* pd_row = pli_down  + (size_t)row * down_ld;
            uint16_t*       pe_row = pli_embed + (size_t)row * total_d;
            for (uint32_t l = 0; l < num_layers; l++) {
                const uint16_t* pd = pd_row + (size_t)l * PLI_D;
                uint16_t*       pe = pe_row + (size_t)l * PLI_D;
                __m512 s0 = _mm512_setzero_ps(), s1 = _mm512_setzero_ps();
                for (uint32_t k = 0; k < PLI_D; k += 32) {
                    __m512 v0 = round_bf16_f32_16(_mm512_mul_ps(bf16_to_f32_16(pd + k), inv_sqrt_d));
                    __m512 v1 = round_bf16_f32_16(_mm512_mul_ps(bf16_to_f32_16(pd + k + 16), inv_sqrt_d));
                    s0 = _mm512_fmadd_ps(v0, v0, s0);
                    s1 = _mm512_fmadd_ps(v1, v1, s1);
                }
                const __m512 inv_rms = _mm512_set1_ps(1.0f / std::sqrt(_mm512_reduce_add_ps(_mm512_add_ps(s0, s1)) * inv_pli + 1e-6f));
                for (uint32_t k = 0; k < PLI_D; k += 32) {
                    __m512 v0 = round_bf16_f32_16(_mm512_mul_ps(bf16_to_f32_16(pd + k), inv_sqrt_d));
                    __m512 v1 = round_bf16_f32_16(_mm512_mul_ps(bf16_to_f32_16(pd + k + 16), inv_sqrt_d));
                    __m512 n0 = round_bf16_f32_16(_mm512_mul_ps(_mm512_mul_ps(bf16_to_f32_16(pli_norm_w + k), v0), inv_rms));
                    __m512 n1 = round_bf16_f32_16(_mm512_mul_ps(_mm512_mul_ps(bf16_to_f32_16(pli_norm_w + k + 16), v1), inv_rms));
                    __m512 r0v = round_bf16_f32_16(_mm512_add_ps(n0, bf16_to_f32_16(pe + k)));
                    __m512 r1v = round_bf16_f32_16(_mm512_add_ps(n1, bf16_to_f32_16(pe + k + 16)));
                    _mm256_storeu_si256((__m256i*)(pe + k),      f32_to_bf16_16_rn(_mm512_mul_ps(r0v, inv_sqrt_2)));
                    _mm256_storeu_si256((__m256i*)(pe + k + 16), f32_to_bf16_16_rn(_mm512_mul_ps(r1v, inv_sqrt_2)));
                }
            }
        }
    }, true, 16);
}

/// Pack a weight from Gemma4e's prefill tiled layout (256x64 col-major blocks) into acc16 VISION w16 format.
/// Zero-pads output rows [Dout_real, Dout_pad) when Dout_pad > Dout_real (e.g., PLI gate 256 -> 1024).
inline void pack_w16_from_prefill(uint8_t* dst, const bf16* w_prefill, uint32_t Din, uint32_t Dout_real, uint32_t Dout_pad) {
    assert(Din % K_SLICE == 0 && Dout_pad % 128 == 0 && Dout_real <= Dout_pad);
    const uint32_t slices = Din / K_SLICE;
    const uint32_t n_groups = Dout_pad / 128;
    prefill_pool().run((int64_t)n_groups * slices, [&](int64_t w0, int64_t w1, int) {
        for (int64_t idx = w0; idx < w1; idx++) {
            const uint32_t p = (uint32_t)(idx / slices);
            const uint32_t s = (uint32_t)(idx % slices);
            for (uint32_t kh = 0; kh < 2; kh++) {
                uint8_t* h = dst + (((size_t)p * slices + s) * 2 + kh) * W16_HALF_BYTES;
                if (128 * p >= Dout_real) {
                    std::memset(h, 0, W16_HALF_BYTES);
                    continue;
                }
                for (uint32_t b = 0; b < 4; b++)
                    for (uint32_t kt = 0; kt < 16; kt++)
                        for (uint32_t j = 0; j < 4; j++)
                            for (uint32_t r = 0; r < 8; r++) {
                                const uint32_t row = 128 * p + 32 * b + 8 * j + r;
                                const uint32_t k0  = K_SLICE * s + 128 * kh + 8 * kt;
                                uint8_t* out9 = h + (((size_t)b * 16 + kt) * 4 + j) * TILE_BYTES + r * 9;
                                if (row >= Dout_real) {
                                    std::memset(out9, 0, 9);
                                    continue;
                                }
                                // Prefill block (bn = row / 64, bk = s), col-major inside block: [row % 64][k % 256]
                                const size_t blk_off = ((size_t)(row / 64) * slices + s) * (256 * 64) + (size_t)(row % 64) * 256;
                                const bf16* src = w_prefill + blk_off + (k0 % 256);
                                float v[8];
                                for (int i = 0; i < 8; i++) v[i] = (float)src[i];
                                pack8_f32_scalar(v, out9);
                            }
                std::memset(h + 4 * 16 * 4 * TILE_BYTES, 0, 128 * sizeof(bf16));  // zero bias
            }
        }
    }, true, 2);
}

/// Generate NPU instruction sequence for MODEL_TYPE=VISION (bf16 row-major x, pre-packed w16 weights).
/// arg 0 = y (bf16 [rows, y_pitch]), arg 1 = x (bf16 [rows, Din]), arg 2 = w (w16 bytes).
inline void gen_seq_w16(npu_sequence* seq, uint32_t rows, uint32_t Din, uint32_t Dout,
                        size_t w_offset, size_t y_offset, int act, size_t x_offset = 0, uint32_t y_pitch = 0) {
    static constexpr npu_tiles IT[8] = {IT0, IT1, IT2, IT3, IT4, IT5, IT6, IT7};
    const bool half = (Dout % ROUND_N == 512);
    assert(rows % ROUND_M == 0 && Din % K_SLICE == 0 && (act == 0 || act == 2));
    assert(Dout % ROUND_N == 0 || (half && Dout >= 3 * 512));
    if (y_pitch == 0) y_pitch = Dout;
    assert(y_pitch >= Dout && y_pitch % 2 == 0);
    assert(w_offset % 4 == 0 && x_offset % 4 == 0 && y_offset % 2 == 0);

    const uint32_t slices = Din / K_SLICE;
    const uint32_t slice_words = 2 * W16_HALF_BYTES / 4;  // 9344 = 16 x 584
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

/// Zero-OpenMP elementwise mul for PLI gate (stride gate_ld, e.g. 1024 for w16) * pli_embed -> hid,
/// with optional in-loop BO syncs (zero extra pool barriers, L2-local).
GEMMA4E_ACC16_AVX512
inline void pli_mul_pool_avx512(
    uint16_t* hid, const uint16_t* gate, uint32_t gate_ld,
    const uint16_t* pli_embed_layer, uint32_t embed_ld,
    int r0, int n, uint32_t PLI_D,
    buffer<bf16>* gate_bo = nullptr, buffer<bf16>* hid_bo = nullptr
) {
    const bool use_sync = (gate_bo != nullptr || hid_bo != nullptr);
    const int row_start = (r0 / 8) * 8;
    const int row_end   = ((r0 + n + 7) / 8) * 8;
    const int n_chunks  = (row_end - row_start) / 8;
    prefill_pool().run(n_chunks, [&](int64_t c0, int64_t c1, int) {
        const int ra = row_start + (int)c0 * 8;
        const int rb = row_start + (int)c1 * 8;
        if (gate_bo) {
            gate_bo->sync_range_from_device_exact((size_t)ra * gate_ld * sizeof(bf16),
                                                  (size_t)(rb - ra) * gate_ld * sizeof(bf16));
        }
        const int lo = std::max(ra, r0), hi = std::min(rb, r0 + n);
        for (int row = lo; row < hi; row++) {
            uint16_t*       hd = hid + (size_t)row * PLI_D;
            const uint16_t* gp = gate + (size_t)row * gate_ld;
            const uint16_t* ep = pli_embed_layer + (size_t)row * embed_ld;
            for (uint32_t d = 0; d < PLI_D; d += 16) {
                __m512 p = _mm512_mul_ps(bf16_to_f32_16(gp + d), bf16_to_f32_16(ep + d));
                _mm256_storeu_si256((__m256i*)(hd + d), f32_to_bf16_16_rn(p));
            }
        }
        if (hid_bo) {
            hid_bo->sync_range_to_device_exact((size_t)ra * PLI_D * sizeof(bf16),
                                               (size_t)(rb - ra) * PLI_D * sizeof(bf16));
        }
    }, !use_sync, 2);
}

/// Zero-OpenMP RoPE + RMSNorm on prefill_pool() with optional in-loop BO syncs.
GEMMA4E_ACC16_AVX512
inline void rope_rms_pool_avx512(
    bf16* data, int D, int L_offset, int L_begin, int L_effective,
    const bf16* norm_w, const float* inv_freq, int DH,
    buffer<bf16>* q_bo = nullptr
) {
    const int n_heads = D / DH;
    const int half_d = DH / 2;
    const float inv_dh = 1.0f / (float)DH;
    prefill_pool().run(L_effective, [&](int64_t a, int64_t b, int) {
        if (q_bo) {
            q_bo->sync_range_from_device_exact((size_t)(L_offset + a) * D * sizeof(bf16),
                                               (size_t)(b - a) * D * sizeof(bf16));
        }
        alignas(64) float cos_buf[256], sin_buf[256];
        for (int64_t i = a; i < b; i++) {
            const int pos = L_begin + (int)i;
            for (int k = 0; k < half_d; k++) {
                float ang = (float)pos * inv_freq[k];
                cos_buf[k] = std::cos(ang);
                sin_buf[k] = std::sin(ang);
            }
            uint16_t* row = reinterpret_cast<uint16_t*>(data + (size_t)(L_offset + (int)i) * D);
            const uint16_t* nw = reinterpret_cast<const uint16_t*>(norm_w);
            for (int h = 0; h < n_heads; h++) {
                uint16_t* hp = row + (size_t)h * DH;
                __m512 s0 = _mm512_setzero_ps(), s1 = _mm512_setzero_ps();
                for (int d = 0; d < DH; d += 32) {
                    __m512 v0 = bf16_to_f32_16(hp + d), v1 = bf16_to_f32_16(hp + d + 16);
                    s0 = _mm512_fmadd_ps(v0, v0, s0);
                    s1 = _mm512_fmadd_ps(v1, v1, s1);
                }
                const __m512 inv = _mm512_set1_ps(1.0f / std::sqrt(_mm512_reduce_add_ps(_mm512_add_ps(s0, s1)) * inv_dh + 1e-6f));
                for (int d = 0; d < half_d; d += 16) {
                    __m512 x0 = round_bf16_f32_16(_mm512_mul_ps(_mm512_mul_ps(bf16_to_f32_16(nw + d), bf16_to_f32_16(hp + d)), inv));
                    __m512 x1 = round_bf16_f32_16(_mm512_mul_ps(_mm512_mul_ps(bf16_to_f32_16(nw + half_d + d), bf16_to_f32_16(hp + half_d + d)), inv));
                    __m512 cs = _mm512_loadu_ps(cos_buf + d);
                    __m512 sn = _mm512_loadu_ps(sin_buf + d);
                    _mm256_storeu_si256((__m256i*)(hp + d),          f32_to_bf16_16_rn(_mm512_fmsub_ps(x0, cs, _mm512_mul_ps(x1, sn))));
                    _mm256_storeu_si256((__m256i*)(hp + half_d + d), f32_to_bf16_16_rn(_mm512_fmadd_ps(x1, cs, _mm512_mul_ps(x0, sn))));
                }
            }
        }
        if (q_bo) {
            q_bo->sync_range_to_device_exact((size_t)(L_offset + a) * D * sizeof(bf16),
                                             (size_t)(b - a) * D * sizeof(bf16));
        }
    }, q_bo == nullptr, 8);
}

/// Zero-OpenMP fused kv_tmp de-interleave + K RoPE + V RMSNorm on prefill_pool().
GEMMA4E_ACC16_AVX512
inline void kv_fused_rope_norm_pool_avx512(
    bf16* k_out, bf16* v_out, const bf16* kv_tmp, int DK, int DV,
    int L_offset, int L_begin, int L_effective,
    const bf16* k_norm_w, const float* inv_freq, int DH
) {
    const int stride = DK + DV;
    const int n_kh = DK / DH;
    const int half_d = DH / 2;
    const float inv_dh = 1.0f / (float)DH;
    const float inv_dv = 1.0f / (float)DV;
    prefill_pool().run(L_effective, [&](int64_t a, int64_t b, int) {
        alignas(64) float cos_buf[256], sin_buf[256];
        for (int64_t i = a; i < b; i++) {
            const int row_idx = L_offset + (int)i;
            const int pos = L_begin + (int)i;
            for (int k = 0; k < half_d; k++) {
                float ang = (float)pos * inv_freq[k];
                cos_buf[k] = std::cos(ang);
                sin_buf[k] = std::sin(ang);
            }
            const uint16_t* src_k = reinterpret_cast<const uint16_t*>(kv_tmp + (size_t)row_idx * stride);
            const uint16_t* src_v = src_k + DK;
            uint16_t* dst_k = reinterpret_cast<uint16_t*>(k_out + (size_t)row_idx * DK);
            uint16_t* dst_v = reinterpret_cast<uint16_t*>(v_out + (size_t)row_idx * DV);
            const uint16_t* nw = reinterpret_cast<const uint16_t*>(k_norm_w);

            // K: RMSNorm + RoPE per head
            for (int h = 0; h < n_kh; h++) {
                const uint16_t* sk = src_k + (size_t)h * DH;
                uint16_t*       dk = dst_k + (size_t)h * DH;
                __m512 s0 = _mm512_setzero_ps(), s1 = _mm512_setzero_ps();
                for (int d = 0; d < DH; d += 32) {
                    __m512 v0 = bf16_to_f32_16(sk + d), v1 = bf16_to_f32_16(sk + d + 16);
                    s0 = _mm512_fmadd_ps(v0, v0, s0);
                    s1 = _mm512_fmadd_ps(v1, v1, s1);
                }
                const __m512 inv = _mm512_set1_ps(1.0f / std::sqrt(_mm512_reduce_add_ps(_mm512_add_ps(s0, s1)) * inv_dh + 1e-6f));
                for (int d = 0; d < half_d; d += 16) {
                    __m512 x0 = round_bf16_f32_16(_mm512_mul_ps(_mm512_mul_ps(bf16_to_f32_16(nw + d), bf16_to_f32_16(sk + d)), inv));
                    __m512 x1 = round_bf16_f32_16(_mm512_mul_ps(_mm512_mul_ps(bf16_to_f32_16(nw + half_d + d), bf16_to_f32_16(sk + half_d + d)), inv));
                    __m512 cs = _mm512_loadu_ps(cos_buf + d);
                    __m512 sn = _mm512_loadu_ps(sin_buf + d);
                    _mm256_storeu_si256((__m256i*)(dk + d),          f32_to_bf16_16_rn(_mm512_fmsub_ps(x0, cs, _mm512_mul_ps(x1, sn))));
                    _mm256_storeu_si256((__m256i*)(dk + half_d + d), f32_to_bf16_16_rn(_mm512_fmadd_ps(x1, cs, _mm512_mul_ps(x0, sn))));
                }
            }

            // V: unweighted RMSNorm over DV
            __m512 sv0 = _mm512_setzero_ps(), sv1 = _mm512_setzero_ps();
            for (int d = 0; d < DV; d += 32) {
                __m512 v0 = bf16_to_f32_16(src_v + d), v1 = bf16_to_f32_16(src_v + d + 16);
                sv0 = _mm512_fmadd_ps(v0, v0, sv0);
                sv1 = _mm512_fmadd_ps(v1, v1, sv1);
            }
            const __m512 inv_v = _mm512_set1_ps(1.0f / std::sqrt(_mm512_reduce_add_ps(_mm512_add_ps(sv0, sv1)) * inv_dv + 1e-6f));
            for (int d = 0; d < DV; d += 32) {
                _mm256_storeu_si256((__m256i*)(dst_v + d),      f32_to_bf16_16_rn(_mm512_mul_ps(bf16_to_f32_16(src_v + d), inv_v)));
                _mm256_storeu_si256((__m256i*)(dst_v + d + 16), f32_to_bf16_16_rn(_mm512_mul_ps(bf16_to_f32_16(src_v + d + 16), inv_v)));
            }
        }
    }, true, 8);
}

/// Parallel 4 KB page-aligned BO syncs across prefill_pool() (static partition, zero overlap).
template <typename T>
inline void parallel_sync_to_device(buffer<T>& bo, size_t total_bytes) {
    if (total_bytes < 64 * 1024) { bo.sync_range_to_device_exact(0, total_bytes); return; }
    const size_t pages = (total_bytes + 4095) / 4096;
    const size_t max_bytes = bo.size() * sizeof(T);
    prefill_pool().run((int64_t)pages, [&](int64_t p0, int64_t p1, int) {
        const size_t off = (size_t)p0 * 4096;
        const size_t end = std::min((size_t)p1 * 4096, std::min(total_bytes, max_bytes));
        if (end > off) bo.sync_range_to_device_exact(off, end - off);
    }, false);
}

template <typename T>
inline void parallel_sync_from_device(buffer<T>& bo, size_t total_bytes) {
    if (total_bytes < 64 * 1024) { bo.sync_range_from_device_exact(0, total_bytes); return; }
    const size_t pages = (total_bytes + 4095) / 4096;
    const size_t max_bytes = bo.size() * sizeof(T);
    prefill_pool().run((int64_t)pages, [&](int64_t p0, int64_t p1, int) {
        const size_t off = (size_t)p0 * 4096;
        const size_t end = std::min((size_t)p1 * 4096, std::min(total_bytes, max_bytes));
        if (end > off) bo.sync_range_from_device_exact(off, end - off);
    }, false);
}

/// Fused pli_final_norm(h) + residual_add + layer_scale + NEXT layer's input_layernorm + acc16 bfp16 pack!
GEMMA4E_ACC16_AVX512
inline void pli_norm_res_scale_and_next_pack_avx512(
    uint8_t* x_bfp, uint16_t* res, const uint16_t* h,
    const uint16_t* pli_nw, float layer_scale, const uint16_t* next_nw,
    int L_padded, int r0, int n, uint32_t D,
    buffer<bf16>* h_bo = nullptr, buffer<uint8_t>* x_bo = nullptr
) {
    const uint32_t groups = (uint32_t)L_padded / 8;
    const size_t grp_bytes = (size_t)(D / 8) * TILE_BYTES;
    const float inv_D = 1.0f / (float)D;
    const __m512 vscale = _mm512_set1_ps(layer_scale);
    const bool use_sync = (h_bo != nullptr || x_bo != nullptr);
    const int unit_g = (use_sync && (groups % 8 == 0)) ? 8 : 1;
    const int n_units = (int)groups / unit_g;
    prefill_pool().run(n_units, [&](int64_t a, int64_t b, int) {
        const int64_t g0 = a * unit_g, g1 = b * unit_g;
        if (h_bo) {
            h_bo->sync_range_from_device_exact((size_t)g0 * 8 * D * sizeof(bf16),
                                               (size_t)(g1 - g0) * 8 * D * sizeof(bf16));
        }
        for (int64_t g = g0; g < g1; g++) {
            uint8_t* gd = x_bfp + (size_t)g * grp_bytes;
            const int row_base = (int)g * 8;
            if (row_base + 8 <= r0 || row_base >= r0 + n) {
                std::memset(gd, 0, grp_bytes);
                continue;
            }
            float inv2[8];
            uint16_t* res_p[8];
            for (int r = 0; r < 8; r++) {
                const int row = row_base + r;
                if (row < r0 || row >= r0 + n) { res_p[r] = nullptr; inv2[r] = 0.0f; continue; }
                const uint16_t* hrow = h + (size_t)row * D;
                uint16_t* rrow = res + (size_t)row * D;
                res_p[r] = rrow;
                __m512 s0 = _mm512_setzero_ps(), s1 = _mm512_setzero_ps();
                for (uint32_t d = 0; d < D; d += 32) {
                    __m512 v0 = bf16_to_f32_16(hrow + d), v1 = bf16_to_f32_16(hrow + d + 16);
                    s0 = _mm512_fmadd_ps(v0, v0, s0);
                    s1 = _mm512_fmadd_ps(v1, v1, s1);
                }
                const __m512 inv1 = _mm512_set1_ps(1.0f / std::sqrt(_mm512_reduce_add_ps(_mm512_add_ps(s0, s1)) * inv_D + 1e-6f));
                __m512 t0 = _mm512_setzero_ps(), t1 = _mm512_setzero_ps();
                for (uint32_t d = 0; d < D; d += 32) {
                    __m512 n0 = round_bf16_f32_16(_mm512_mul_ps(_mm512_mul_ps(bf16_to_f32_16(pli_nw + d), bf16_to_f32_16(hrow + d)), inv1));
                    __m512 n1 = round_bf16_f32_16(_mm512_mul_ps(_mm512_mul_ps(bf16_to_f32_16(pli_nw + d + 16), bf16_to_f32_16(hrow + d + 16)), inv1));
                    __m512 u0 = round_bf16_f32_16(_mm512_mul_ps(round_bf16_f32_16(_mm512_add_ps(n0, bf16_to_f32_16(rrow + d))), vscale));
                    __m512 u1 = round_bf16_f32_16(_mm512_mul_ps(round_bf16_f32_16(_mm512_add_ps(n1, bf16_to_f32_16(rrow + d + 16))), vscale));
                    _mm256_storeu_si256((__m256i*)(rrow + d),      f32_to_bf16_16_rn(u0));
                    _mm256_storeu_si256((__m256i*)(rrow + d + 16), f32_to_bf16_16_rn(u1));
                    t0 = _mm512_fmadd_ps(u0, u0, t0);
                    t1 = _mm512_fmadd_ps(u1, u1, t1);
                }
                inv2[r] = 1.0f / std::sqrt(_mm512_reduce_add_ps(_mm512_add_ps(t0, t1)) * inv_D + 1e-6f);
            }
            for (uint32_t d = 0; d < D; d += 16) {
                const __m512 wv = bf16_to_f32_16(next_nw + d);
                uint8_t* tile0 = gd + (size_t)(d / 8) * TILE_BYTES;
                for (int r = 0; r < 8; r++) {
                    uint8_t* d0 = tile0 + (size_t)r * 9;
                    if (!res_p[r]) { std::memset(d0, 0, 9); std::memset(d0 + TILE_BYTES, 0, 9); }
                    else {
                        __m512 vb = round_bf16_f32_16(_mm512_mul_ps(_mm512_mul_ps(wv, bf16_to_f32_16(res_p[r] + d)), _mm512_set1_ps(inv2[r])));
                        pack16_f32(vb, d0, d0 + TILE_BYTES);
                    }
                }
            }
        }
        if (x_bo) {
            x_bo->sync_range_to_device_exact((size_t)g0 * grp_bytes, (size_t)(g1 - g0) * grp_bytes);
        }
    }, !use_sync, 4);
}

/// Fused pli_final_norm(h) + residual_add + layer_scale -> updates res in one pass.
GEMMA4E_ACC16_AVX512
inline void pli_norm_res_scale_avx512(
    uint16_t* res, const uint16_t* h, const uint16_t* nw, float layer_scale, int r0, int n, uint32_t D
) {
    const float inv_D = 1.0f / (float)D;
    const __m512 vscale = _mm512_set1_ps(layer_scale);
    prefill_pool().run(n, [&](int64_t a, int64_t b, int) {
        for (int64_t i = a; i < b; i++) {
            const int row = r0 + (int)i;
            const uint16_t* hrow = h + (size_t)row * D;
            uint16_t* rrow = res + (size_t)row * D;
            __m512 s0 = _mm512_setzero_ps(), s1 = _mm512_setzero_ps();
            for (uint32_t d = 0; d < D; d += 32) {
                __m512 v0 = bf16_to_f32_16(hrow + d), v1 = bf16_to_f32_16(hrow + d + 16);
                s0 = _mm512_fmadd_ps(v0, v0, s0);
                s1 = _mm512_fmadd_ps(v1, v1, s1);
            }
            const __m512 inv = _mm512_set1_ps(1.0f / std::sqrt(_mm512_reduce_add_ps(_mm512_add_ps(s0, s1)) * inv_D + 1e-6f));
            for (uint32_t d = 0; d < D; d += 32) {
                __m512 n0 = round_bf16_f32_16(_mm512_mul_ps(_mm512_mul_ps(bf16_to_f32_16(nw + d), bf16_to_f32_16(hrow + d)), inv));
                __m512 n1 = round_bf16_f32_16(_mm512_mul_ps(_mm512_mul_ps(bf16_to_f32_16(nw + d + 16), bf16_to_f32_16(hrow + d + 16)), inv));
                __m512 u0 = _mm512_mul_ps(round_bf16_f32_16(_mm512_add_ps(n0, bf16_to_f32_16(rrow + d))), vscale);
                __m512 u1 = _mm512_mul_ps(round_bf16_f32_16(_mm512_add_ps(n1, bf16_to_f32_16(rrow + d + 16))), vscale);
                _mm256_storeu_si256((__m256i*)(rrow + d),      f32_to_bf16_16_rn(u0));
                _mm256_storeu_si256((__m256i*)(rrow + d + 16), f32_to_bf16_16_rn(u1));
            }
        }
    }, true, 16);
}

/// Generate NPU instruction sequence for SHARE_Q4_1 / SHARE_Q4_1_GLU.
/// Supports Dout % 1024 == 0, or Dout % 1024 == 512 with Dout >= 1536 and !glu (leading half round).
inline void gen_seq(npu_sequence* seq, uint32_t rows, uint32_t Din, uint32_t Dout,
                    size_t w_offset, size_t y_offset, int act, size_t x_offset = 0,
                    uint32_t y_pitch = 0, bool x_hid = false, size_t scratch_byte_off = 0,
                    bool rn_outer = false, bool write_rtp = true) {
    static constexpr npu_tiles IT[8] = {IT0, IT1, IT2, IT3, IT4, IT5, IT6, IT7};
    const bool glu = (act == 3 || act == 5 || act == 7);
    const bool compact_glu = (act == 5 || act == 7);
    const bool half = (Dout % ROUND_N == 512);
    assert(rows % ROUND_M == 0 && Din % K_SLICE == 0);
    assert(Dout % ROUND_N == 0 || (half && !glu && Dout >= 3 * 512));
    assert(act == 0 || act == 2 || act == 3 || act == 5 || act == 7);
    assert(!x_hid || Din / K_SLICE <= 64);
    if (y_pitch == 0) y_pitch = Dout;
    assert(y_pitch >= Dout && y_pitch % 2 == 0);
    assert(w_offset % 4 == 0 && x_offset % 4 == 0 && y_offset % 2 == 0);

    const uint32_t slices = Din / K_SLICE;
    const uint32_t pair_words = 2 * QW_BLOCK_WORDS;  // 2560 words (8 x 320 for shim BD dim <= 1023)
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

    const uint32_t rounds_m = rows / ROUND_M;
    const uint32_t base_n   = half ? 512u : 0u;
    const uint32_t base_p   = half ? 8u : 0u;
    const uint32_t rounds_n = (Dout - base_n) / ROUND_N;

    if (rn_outer) {
        if (half) {
            for (uint32_t rm = 0; rm < rounds_m; rm++)
                emit(rm, [](uint32_t c) { return 2 * (c % 4); }, 1, [](uint32_t c) { return c < 4 ? 0u : 1024u; });
        }
        for (uint32_t rn = 0; rn < rounds_n; rn++) {
            for (uint32_t rm = 0; rm < rounds_m; rm++) {
                if (glu)
                    emit(rm, [&](uint32_t c) { return 16 * rn + c; }, 8, [&](uint32_t c) { return ROUND_N * rn + 512 * (c / 4); });
                else
                    emit(rm, [&](uint32_t c) { return base_p + 16 * rn + 2 * c; }, 1,
                         [&](uint32_t c) { return base_n + ROUND_N * rn + 512 * (c / 4); });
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
                    emit(rm, [&](uint32_t c) { return base_p + 16 * rn + 2 * c; }, 1,
                         [&](uint32_t c) { return base_n + ROUND_N * rn + 512 * (c / 4); });
            }
        }
    }
    for (uint32_t c = 0; c < 8; c++) {
        seq->npu_dma_wait(IT[c], S2MM, it_channel_0);
        if (act == 5) seq->npu_dma_wait(IT[c], S2MM, it_channel_0);
    }
    seq->cmds2seq();
}

/// \brief Projections of the caching layers on SHARE_Q4_1 acc16 (mm_acc16s.xclbin).
class gemma4e_acc16_block {
public:
    enum kind_t { Q = 0, K, V, KV, QKV, O, UP_GATE, DOWN, O_H0, O_H1, UG_H0, UG_H1, DN_H0, DN_H1, NUM_KINDS };

    /// Check whether a model's caching-layer dimensions fit SHARE_Q4_1 (512x1024).
    static bool supports(const gemma4e_desc* d) {
        auto ok_n = [](uint32_t n) { return n % 1024 == 0 || (n % 512 == 0 && n >= 1536); };
        if (d->D % 256 != 0 || !ok_n(d->D)) return false;
        if (d->INTERMEDIATE_SIZE % 512 != 0 || (2 * d->INTERMEDIATE_SIZE) % 1024 != 0) return false;
        for (int slot = 0; slot < 2; slot++) {
            const gemma4e_layer_type_t t = slot ? e_gemma4e_global_layer : e_gemma4e_swa_layer;
            const uint32_t dq = d->get_DQ(t), dk = d->get_DK(t), dv = d->get_DV(t);
            if (dq % 256 != 0) return false;
            const bool sep_kv   = ok_n(dq) && ok_n(dk) && ok_n(dv);
            const bool fused_kv = ok_n(dq) && ok_n(dk + dv);
            const bool fused_qkv = ok_n(dq + dk + dv);
            if (!sep_kv && !fused_kv && !fused_qkv) return false;
        }
        return true;
    }

    gemma4e_acc16_block(gemma4e_desc* desc, npu_xclbin_manager* npu, npu_app_manager* manager)
        : desc(desc), npu(npu) {
        for (int slot = 0; slot < 2; slot++) {
            const gemma4e_layer_type_t t = slot ? e_gemma4e_global_layer : e_gemma4e_swa_layer;
            const uint32_t dk = desc->get_DK(t), dv = desc->get_DV(t);
            auto ok_n = [](uint32_t n) { return n % 1024 == 0 || (n % 512 == 0 && n >= 1536); };
            if (ok_n(dk) && ok_n(dv)) {
                kv_mode_[slot] = KV_SEPARATE;
            } else if (ok_n(dk + dv)) {
                kv_mode_[slot] = KV_FUSED;
            } else {
                kv_mode_[slot] = QKV_FUSED;
            }
            for (int kind = 0; kind < NUM_KINDS; kind++) apps[slot][kind] = manager->create_app();
        }
    }

    enum kv_mode_t { KV_SEPARATE = 0, KV_FUSED = 1, QKV_FUSED = 2 };
    kv_mode_t kv_mode(gemma4e_layer_type_t type) const { return kv_mode_[is_global_layer(type) ? 1 : 0]; }

    void setup(int rows, int glu_act = 5,
               const std::vector<uint32_t>* to_glu_txn = nullptr,
               const std::vector<uint32_t>* from_glu_txn = nullptr) {
        if (rows == rows_ && glu_act == glu_act_) return;
        assert(rows % ROUND_M == 0);
        const uint32_t D = desc->D;
        const uint32_t max_dq = std::max(desc->DQ, desc->SWA_DQ);
        const uint32_t max_kv = std::max(desc->DK + desc->DV, desc->SWA_DK + desc->SWA_DV);
        const uint32_t max_qkv = std::max(desc->DQ + desc->DK + desc->DV, desc->SWA_DQ + desc->SWA_DK + desc->SWA_DV);

        if (rows > alloc_rows_) {
            x_hidden = npu->create_bo_buffer<uint8_t>(x_bytes(rows, D));
            x_attn   = npu->create_bo_buffer<uint8_t>(x_bytes(rows, max_dq));
            x_hid    = npu->create_bo_buffer<uint8_t>(hid_bytes_s(rows, desc->INTERMEDIATE_SIZE));
            kv_tmp   = npu->create_bo_buffer<bf16>((size_t)rows * std::max(max_kv, max_qkv));
            k_host   = buffer<bf16>((size_t)rows * std::max(desc->DK, desc->SWA_DK));
            v_host   = buffer<bf16>((size_t)rows * std::max(desc->DV, desc->SWA_DV));
            alloc_rows_ = rows;
        }

        for (int slot = 0; slot < 2; slot++) {
            const gemma4e_layer_type_t type = slot ? e_gemma4e_global_layer : e_gemma4e_swa_layer;
            gemma4e_layer_weight_def& W = desc->weight_desc(type);
            const uint32_t I  = desc->get_intermediate_size(type);
            const uint32_t DQ = desc->get_DQ(type);
            const uint32_t DK = desc->get_DK(type);
            const uint32_t DV = desc->get_DV(type);

            if (kv_mode_[slot] == QKV_FUSED) {
                gen_seq(apps[slot][QKV].seq(), rows, D, DQ + DK + DV, W.attn_q.offset, 0, 0);
            } else {
                gen_seq(apps[slot][Q].seq(), rows, D, DQ, W.attn_q.offset, 0, 0);
                if (kv_mode_[slot] == KV_SEPARATE) {
                    gen_seq(apps[slot][K].seq(), rows, D, DK, W.attn_k.offset, 0, 0);
                    gen_seq(apps[slot][V].seq(), rows, D, DV, W.attn_v.offset, 0, 0);
                } else {
                    gen_seq(apps[slot][KV].seq(), rows, D, DK + DV, W.attn_k.offset, 0, 0);
                }
            }
            gen_seq(apps[slot][O].seq(), rows, DQ, D, W.attn_output.offset, 0, 0, 0, 0, false, 0, true /*rn_outer*/);
            gen_seq(apps[slot][UP_GATE].seq(), rows, D, 2 * I, W.ffn_up_gate.offset, 0, glu_act);
            if (to_glu_txn && !to_glu_txn->empty()) apps[slot][UP_GATE].seq()->prepend_raw_txn(*to_glu_txn);
            gen_seq(apps[slot][DOWN].seq(), rows, I, D, W.ffn_down.offset, 0, 0, 0, 0, true /*x_hid*/, 0, true /*rn_outer*/);
            if (from_glu_txn && !from_glu_txn->empty()) apps[slot][DOWN].seq()->prepend_raw_txn(*from_glu_txn);
            // 2-chunk pipeline sequences (H = rows / 2, exact multiple of 512) for overlapping host stages with NPU!
            if (rows >= 1024 && (rows / 2) % ROUND_M == 0) {
                const uint32_t H = (uint32_t)(rows / 2);
                gen_seq(apps[slot][O_H0].seq(),  H, DQ, D, W.attn_output.offset, 0,              0, 0,                  0, false, 0, true);
                gen_seq(apps[slot][O_H1].seq(),  H, DQ, D, W.attn_output.offset, (size_t)H * D,  0, x_bytes(H, DQ),     0, false, 0, true);
                gen_seq(apps[slot][UG_H0].seq(), H, D, 2 * I, W.ffn_up_gate.offset, 0, glu_act, 0);
                gen_seq(apps[slot][UG_H1].seq(), H, D, 2 * I, W.ffn_up_gate.offset, 0, glu_act, x_bytes(H, D));
                gen_seq(apps[slot][DN_H0].seq(), H, I, D, W.ffn_down.offset, 0,             0, 0, 0, true, 0, true);
                gen_seq(apps[slot][DN_H1].seq(), H, I, D, W.ffn_down.offset, (size_t)H * D, 0, 0, 0, true, 0, true);
            }
        }
#if defined(FLM_USE_HRX)
        // HRX tracks BO coherence per whole buffer; avoid overlapping O_H0 execution with x_attn flush_range.
        has_half_pipe_ = false;
#else
        has_half_pipe_ = (rows >= 1024 && (rows / 2) % ROUND_M == 0);
#endif
        rows_ = rows;
        glu_act_ = glu_act;
    }

    bool has_half_pipe() const { return has_half_pipe_; }

    npu_app& app(kind_t kind, gemma4e_layer_type_t type) { return apps[is_global_layer(type) ? 1 : 0][kind]; }

    void pack(buffer<uint8_t>& dst, buffer<bf16>& src, int rows, int row_begin, int row_end, uint32_t width, bool sync_src = false) {
        pack_x_bf16(dst.data(), reinterpret_cast<const uint16_t*>(src.data()), rows, row_begin, row_end, width,
                    sync_src ? &src : nullptr, &dst);
    }

    buffer<uint8_t> x_hidden;
    buffer<uint8_t> x_attn;
    buffer<uint8_t> x_hid;   ///< compact bfp16 output of UP_GATE (act=5/7), input of DOWN (x_hid=true)
    buffer<bf16>    kv_tmp;  ///< output of fused KV or QKV dispatch
    buffer<bf16>    k_host;  ///< host-only scratch for fused KV/QKV (never leaves dirty lines in device BOs)
    buffer<bf16>    v_host;
    bool            x_hidden_ready = false;    ///< true when fused norm+pack already filled & synced x_hidden
    flm_rt::run     pending_o_h1;              ///< async O_H1 run overlapped with post_res_norm_pack(h0)
    bool            has_pending_o_h1 = false;

private:
    gemma4e_desc* desc;
    npu_xclbin_manager* npu;
    npu_app apps[2][NUM_KINDS];
    kv_mode_t kv_mode_[2] = {KV_SEPARATE, KV_SEPARATE};
    int rows_ = -1;
    int glu_act_ = -1;
    int alloc_rows_ = 0;
    bool has_half_pipe_ = false;
};

}  // namespace gemma4e_acc16
