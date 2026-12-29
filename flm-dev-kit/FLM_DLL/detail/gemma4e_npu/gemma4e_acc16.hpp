// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.
#pragma once
/// @file gemma4e_acc16.hpp
/// @brief High-throughput Gemma4E text prefill on SHARE_Q4_1 acc16 + fused control-packet switches
///        (mm, mm_glu compact GeGLU act==7, w16 TEXT_W16 PLI, 4-KV-shim swa, 2-KV-shim attn).
///
/// Kill switches:
///   FLM_GEMMA4E_NO_ACC16=1   disables this entire path (restores stock path)
///   FLM_GEMMA4E_NO_SWITCH=1  disables switches (restores stock path)

#include <algorithm>
#include <atomic>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <immintrin.h>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "npu_utils/npu_utils.hpp"
#include "gemma4e_npu_def.hpp"
#include "gemma4e_cpu_functions.hpp"
#include "gemma4e_launch.hpp"
#include "gemma4e_prof.hpp"

namespace gemma4e_acc16 {

/// Lightweight parallel-for wrapper using OpenMP (supported on both GCC -fopenmp and MSVC /openmp).
class host_pool {
public:
    explicit host_pool(int threads) : T(std::max(1, threads)) {}
    host_pool(const host_pool&) = delete;
    host_pool& operator=(const host_pool&) = delete;
    int threads() const { return T; }

    template <typename Fn>
    void run(int64_t n, Fn&& fn, bool dynamic = true) {
        if (n <= 0) return;
        if (T <= 1 || n == 1) { fn(0, n); return; }
        const int active = (int)std::min<int64_t>(T, n);
        if (dynamic && n >= active * 2) {
            const int64_t chunk = std::max<int64_t>(1, n / (active * 6));
            const int n_chunks = (int)((n + chunk - 1) / chunk);
            #pragma omp parallel for num_threads(active) schedule(dynamic, 1)
            for (int c = 0; c < n_chunks; c++) {
                const int64_t a = (int64_t)c * chunk;
                fn(a, std::min(n, a + chunk));
            }
            return;
        }
        #pragma omp parallel for num_threads(active) schedule(static)
        for (int tid = 0; tid < active; tid++) {
            const int64_t base = n / active;
            const int64_t rem  = n % active;
            const int64_t a = tid * base + std::min<int64_t>(tid, rem);
            const int64_t b = a + base + (tid < rem ? 1 : 0);
            fn(a, b);
        }
    }

private:
    int T = 1;
};

inline int host_threads() {
    if (const char* e = std::getenv("FLM_PREFILL_THREADS")) {
        int v = std::atoi(e);
        if (v > 0 && v <= 32) return v;
    }
    int hw = (int)std::thread::hardware_concurrency();
    return std::clamp(hw > 0 ? hw / 2 : 8, 4, 12);
}

inline host_pool& prefill_pool() {
    static host_pool p(host_threads());
    return p;
}

// ---- Constants (lockstep with dequant_mm_bfp16_acc16_512x1024 SHARE_Q4_1 & TEXT_W16) ----
static constexpr uint32_t K_DIV_K_ADDR       = 5376;
static constexpr uint32_t ACT_ADDR           = 5440;
static constexpr uint32_t ROUND_M            = 512;
static constexpr uint32_t ROUND_N            = 1024;
static constexpr uint32_t K_SLICE            = 256;
static constexpr uint32_t TILE_BYTES         = 72;
static constexpr uint32_t QW_BLOCK_BYTES     = 5120;
static constexpr uint32_t QW_BLOCK_WORDS     = QW_BLOCK_BYTES / 4; // 1280
static constexpr uint32_t HID_REGION_BYTES_S = 72 * 1024;
static constexpr uint32_t W16_HALF_BYTES     = 4 * 16 * 4 * TILE_BYTES + 128 * 2; // 18688

inline size_t x_bytes(size_t rows, uint32_t Din) { return rows * Din / 8 * 9; }
inline size_t hid_bytes_compact(size_t rows, uint32_t channels) {
    return (rows / 256) * (channels / K_SLICE) * HID_REGION_BYTES_S;
}
inline size_t w16_bytes(uint32_t Din, uint32_t Dout) {
    return (size_t)(Dout / 128) * (Din / K_SLICE) * 2 * W16_HALF_BYTES;
}

// ---- AVX-512 bfp16 packing & host helpers ----
inline __m512 load_bf16_16(const uint16_t* p) {
    return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)p)), 16));
}

inline void store_bf16_16(uint16_t* p, __m512 v) {
    // Round to nearest even bf16
    const __m512i u = _mm512_castps_si512(v);
    const __m512i bias = _mm512_add_epi32(_mm512_set1_epi32(0x7FFF), _mm512_and_si512(_mm512_srli_epi32(u, 16), _mm512_set1_epi32(1)));
    const __m256i b = _mm512_cvtepi32_epi16(_mm512_srli_epi32(_mm512_add_epi32(u, bias), 16));
    _mm256_storeu_si256((__m256i*)p, b);
}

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

inline void pack_block_scalar(const float* v, uint8_t* b) {
    uint32_t e = 0;
    for (int i = 0; i < 8; i++) { uint32_t u; std::memcpy(&u, &v[i], 4); e = std::max(e, (u >> 23) & 0xFF); }
    if (e < 6) { std::memset(b, 0, 9); return; }
    const float scale = std::ldexp(1.0f, 133 - (int)e);
    b[0] = (uint8_t)e;
    for (int i = 0; i < 8; i++) {
        const float q = std::nearbyint(v[i] * scale);
        b[1 + i] = (uint8_t)(int8_t)std::clamp(q, -128.0f, 127.0f);
    }
}

/// Pack rows [row_a, row_b) (8-row aligned) of [rows, Din] bf16 -> bfp16 x tiles; rows outside [r0, r0+n) zeroed.
inline void pack_x_bf16_range(uint8_t* dst, const bf16* src, int row_a, int row_b, int r0, int n, uint32_t Din) {
    const uint32_t kt_n = Din / 8;
    const size_t grp_bytes = (size_t)kt_n * TILE_BYTES;
    const int g_start = row_a / 8, n_grp = (row_b - row_a) / 8;
    prefill_pool().run(n_grp, [&](int64_t ga, int64_t gb) {
        for (int64_t gi = ga; gi < gb; gi++) {
            const int64_t g = g_start + gi;
            uint8_t* gdst = dst + (size_t)g * grp_bytes;
            const int base_r = (int)(g * 8);
            if (base_r + 8 <= r0 || base_r >= r0 + n) {
                std::memset(gdst, 0, grp_bytes);
                continue;
            }
            const bool full = (base_r >= r0 && base_r + 8 <= r0 + n);
            if (full) {
                const uint16_t* rp[8];
                for (int r = 0; r < 8; r++) rp[r] = reinterpret_cast<const uint16_t*>(src + (size_t)(base_r + r) * Din);
                uint8_t* d = gdst;
                for (uint32_t kt = 0; kt < kt_n; kt += 2, d += 2 * TILE_BYTES) {
                    const uint32_t k = kt * 8;
                    for (int r = 0; r < 8; r++)
                        pack16_f32(load_bf16_16(rp[r] + k), d + r * 9, d + TILE_BYTES + r * 9);
                }
            } else {
                std::memset(gdst, 0, grp_bytes);
                for (int r = 0; r < 8; r++) {
                    const int row = base_r + r;
                    if (row < r0 || row >= r0 + n) continue;
                    const uint16_t* s = reinterpret_cast<const uint16_t*>(src + (size_t)row * Din);
                    uint8_t* d = gdst + (size_t)r * 9;
                    for (uint32_t kt = 0; kt < kt_n; kt += 2, s += 16, d += 2 * TILE_BYTES)
                        pack16_f32(load_bf16_16(s), d, d + TILE_BYTES);
                }
            }
        }
    });
}
inline void pack_x_bf16(uint8_t* dst, const bf16* src, int rows, int r0, int n, uint32_t Din) {
    pack_x_bf16_range(dst, src, 0, rows, r0, n, Din);
}

/// Fused RMSNorm(src, w) -> bfp16 x tiles for rows [row_a, row_b).
inline void rms_norm_and_pack_x_range(uint8_t* dst, const bf16* src, const bf16* w, int row_a, int row_b, int r0, int n, uint32_t D) {
    const uint32_t kt_n = D / 8;
    const size_t grp_bytes = (size_t)kt_n * TILE_BYTES;
    const int g_start = row_a / 8, n_grp = (row_b - row_a) / 8;
    const float inv_D = 1.0f / (float)D;
    const uint16_t* wu = reinterpret_cast<const uint16_t*>(w);
    prefill_pool().run(n_grp, [&](int64_t ga, int64_t gb) {
        for (int64_t gi = ga; gi < gb; gi++) {
            const int64_t g = g_start + gi;
            uint8_t* gdst = dst + (size_t)g * grp_bytes;
            const int base_r = (int)(g * 8);
            if (base_r + 8 <= r0 || base_r >= r0 + n) {
                std::memset(gdst, 0, grp_bytes);
                continue;
            }
            const bool full = (base_r >= r0 && base_r + 8 <= r0 + n);
            if (full) {
                const uint16_t* rp[8];
                __m512 vr[8];
                for (int r = 0; r < 8; r++) {
                    rp[r] = reinterpret_cast<const uint16_t*>(src + (size_t)(base_r + r) * D);
                    __m512 ss = _mm512_setzero_ps();
                    for (uint32_t k = 0; k < D; k += 16) {
                        __m512 v = load_bf16_16(rp[r] + k);
                        ss = _mm512_fmadd_ps(v, v, ss);
                    }
                    vr[r] = _mm512_set1_ps(1.0f / std::sqrt(_mm512_reduce_add_ps(ss) * inv_D + 1e-6f));
                }
                uint8_t* d = gdst;
                for (uint32_t kt = 0; kt < kt_n; kt += 2, d += 2 * TILE_BYTES) {
                    const uint32_t k = kt * 8;
                    const __m512 vw = load_bf16_16(wu + k);
                    for (int r = 0; r < 8; r++) {
                        __m512 v = _mm512_mul_ps(_mm512_mul_ps(load_bf16_16(rp[r] + k), vr[r]), vw);
                        pack16_f32(v, d + r * 9, d + TILE_BYTES + r * 9);
                    }
                }
            } else {
                std::memset(gdst, 0, grp_bytes);
                for (int r = 0; r < 8; r++) {
                    const int row = base_r + r;
                    if (row < r0 || row >= r0 + n) continue;
                    const uint16_t* s = reinterpret_cast<const uint16_t*>(src + (size_t)row * D);
                    __m512 ss = _mm512_setzero_ps();
                    for (uint32_t k = 0; k < D; k += 16) {
                        __m512 v = load_bf16_16(s + k);
                        ss = _mm512_fmadd_ps(v, v, ss);
                    }
                    const __m512 vr = _mm512_set1_ps(1.0f / std::sqrt(_mm512_reduce_add_ps(ss) * inv_D + 1e-6f));
                    uint8_t* d = gdst + (size_t)r * 9;
                    for (uint32_t kt = 0; kt < kt_n; kt += 2, d += 2 * TILE_BYTES) {
                        const uint32_t k = kt * 8;
                        pack16_f32(_mm512_mul_ps(_mm512_mul_ps(load_bf16_16(s + k), vr), load_bf16_16(wu + k)), d, d + TILE_BYTES);
                    }
                }
            }
        }
    });
}
inline void rms_norm_and_pack_x(uint8_t* dst, const bf16* src, const bf16* w, int rows, int r0, int n, uint32_t D) {
    rms_norm_and_pack_x_range(dst, src, w, 0, rows, r0, n, D);
}

/// Fused: residual += RMSNorm(x, w_post), then pack RMSNorm(residual, w_next) -> x_dst for rows [row_a, row_b).
inline void post_norm_resid_and_pack_next_range(bf16* resid, const bf16* x, const bf16* w_post,
                                                uint8_t* x_dst, const bf16* w_next,
                                                int row_a, int row_b, int r0, int n, uint32_t D) {
    const uint32_t kt_n = D / 8;
    const size_t grp_bytes = (size_t)kt_n * TILE_BYTES;
    const int g_start = row_a / 8, n_grp = (row_b - row_a) / 8;
    const float inv_D = 1.0f / (float)D;
    const uint16_t* wp = reinterpret_cast<const uint16_t*>(w_post);
    const uint16_t* wn = w_next ? reinterpret_cast<const uint16_t*>(w_next) : nullptr;
    prefill_pool().run(n_grp, [&](int64_t ga, int64_t gb) {
        for (int64_t gi = ga; gi < gb; gi++) {
            const int64_t g = g_start + gi;
            uint8_t* gdst = x_dst + (size_t)g * grp_bytes;
            const int base_r = (int)(g * 8);
            if (base_r + 8 <= r0 || base_r >= r0 + n) {
                std::memset(gdst, 0, grp_bytes);
                continue;
            }
            const bool full = (base_r >= r0 && base_r + 8 <= r0 + n);
            if (full) {
                uint16_t* sr[8];
                __m512 vr2[8];
                for (int r = 0; r < 8; r++) {
                    const uint16_t* sx = reinterpret_cast<const uint16_t*>(x + (size_t)(base_r + r) * D);
                    sr[r] = reinterpret_cast<uint16_t*>(resid + (size_t)(base_r + r) * D);
                    __m512 ss1 = _mm512_setzero_ps();
                    for (uint32_t k = 0; k < D; k += 16) {
                        __m512 v = load_bf16_16(sx + k);
                        ss1 = _mm512_fmadd_ps(v, v, ss1);
                    }
                    const __m512 vr1 = _mm512_set1_ps(1.0f / std::sqrt(_mm512_reduce_add_ps(ss1) * inv_D + 1e-6f));
                    __m512 ss2 = _mm512_setzero_ps();
                    for (uint32_t k = 0; k < D; k += 16) {
                        __m512 nx = _mm512_mul_ps(_mm512_mul_ps(load_bf16_16(sx + k), vr1), load_bf16_16(wp + k));
                        __m512 nr = _mm512_add_ps(load_bf16_16(sr[r] + k), nx);
                        store_bf16_16(sr[r] + k, nr);
                        if (wn) {
                            __m512 nrb = load_bf16_16(sr[r] + k);
                            ss2 = _mm512_fmadd_ps(nrb, nrb, ss2);
                        }
                    }
                    if (wn) vr2[r] = _mm512_set1_ps(1.0f / std::sqrt(_mm512_reduce_add_ps(ss2) * inv_D + 1e-6f));
                }
                uint8_t* d = gdst;
                if (wn) {
                    for (uint32_t kt = 0; kt < kt_n; kt += 2, d += 2 * TILE_BYTES) {
                        const uint32_t k = kt * 8;
                        const __m512 vw = load_bf16_16(wn + k);
                        for (int r = 0; r < 8; r++)
                            pack16_f32(_mm512_mul_ps(_mm512_mul_ps(load_bf16_16(sr[r] + k), vr2[r]), vw),
                                       d + r * 9, d + TILE_BYTES + r * 9);
                    }
                } else {
                    for (uint32_t kt = 0; kt < kt_n; kt += 2, d += 2 * TILE_BYTES) {
                        const uint32_t k = kt * 8;
                        for (int r = 0; r < 8; r++)
                            pack16_f32(load_bf16_16(sr[r] + k), d + r * 9, d + TILE_BYTES + r * 9);
                    }
                }
            } else {
                std::memset(gdst, 0, grp_bytes);
                for (int r = 0; r < 8; r++) {
                    const int row = base_r + r;
                    if (row < r0 || row >= r0 + n) continue;
                    const uint16_t* sx = reinterpret_cast<const uint16_t*>(x + (size_t)row * D);
                    uint16_t* sr = reinterpret_cast<uint16_t*>(resid + (size_t)row * D);
                    __m512 ss1 = _mm512_setzero_ps();
                    for (uint32_t k = 0; k < D; k += 16) { __m512 v = load_bf16_16(sx + k); ss1 = _mm512_fmadd_ps(v, v, ss1); }
                    const __m512 vr1 = _mm512_set1_ps(1.0f / std::sqrt(_mm512_reduce_add_ps(ss1) * inv_D + 1e-6f));
                    __m512 ss2 = _mm512_setzero_ps();
                    for (uint32_t k = 0; k < D; k += 16) {
                        __m512 nx = _mm512_mul_ps(_mm512_mul_ps(load_bf16_16(sx + k), vr1), load_bf16_16(wp + k));
                        __m512 nr = _mm512_add_ps(load_bf16_16(sr + k), nx);
                        store_bf16_16(sr + k, nr);
                        if (wn) { __m512 nrb = load_bf16_16(sr + k); ss2 = _mm512_fmadd_ps(nrb, nrb, ss2); }
                    }
                    uint8_t* d = gdst + (size_t)r * 9;
                    if (wn) {
                        const __m512 vr2 = _mm512_set1_ps(1.0f / std::sqrt(_mm512_reduce_add_ps(ss2) * inv_D + 1e-6f));
                        for (uint32_t kt = 0; kt < kt_n; kt += 2, d += 2 * TILE_BYTES) {
                            const uint32_t k = kt * 8;
                            pack16_f32(_mm512_mul_ps(_mm512_mul_ps(load_bf16_16(sr + k), vr2), load_bf16_16(wn + k)), d, d + TILE_BYTES);
                        }
                    } else {
                        for (uint32_t kt = 0; kt < kt_n; kt += 2, d += 2 * TILE_BYTES)
                            pack16_f32(load_bf16_16(sr + kt * 8), d, d + TILE_BYTES);
                    }
                }
            }
        }
    });
}
inline void post_norm_resid_and_pack_next(bf16* resid, const bf16* x, const bf16* w_post,
                                          uint8_t* x_dst, const bf16* w_next,
                                          int rows, int r0, int n, uint32_t D) {
    post_norm_resid_and_pack_next_range(resid, x, w_post, x_dst, w_next, 0, rows, r0, n, D);
}

/// Fused PLI epilogue + next layer input RMSNorm & pack for rows [row_a, row_b).
inline void pli_post_and_pack_next_qkv_range(bf16* resid, const bf16* x, const bf16* w_norm, float layer_scale,
                                             uint8_t* x_next_dst, const bf16* w_next_in,
                                             int row_a, int row_b, int r0, int n, uint32_t D) {
    const uint32_t kt_n = D / 8;
    const size_t grp_bytes = (size_t)kt_n * TILE_BYTES;
    const int g_start = row_a / 8, n_grp = (row_b - row_a) / 8;
    const float inv_D = 1.0f / (float)D;
    const uint16_t* wn = reinterpret_cast<const uint16_t*>(w_norm);
    const uint16_t* wi = reinterpret_cast<const uint16_t*>(w_next_in);
    const __m512 vsc = _mm512_set1_ps(layer_scale);
    prefill_pool().run(n_grp, [&](int64_t ga, int64_t gb) {
        for (int64_t gi = ga; gi < gb; gi++) {
            const int64_t g = g_start + gi;
            uint8_t* gdst = x_next_dst + (size_t)g * grp_bytes;
            const int base_r = (int)(g * 8);
            if (base_r + 8 <= r0 || base_r >= r0 + n) {
                std::memset(gdst, 0, grp_bytes);
                continue;
            }
            const bool full = (base_r >= r0 && base_r + 8 <= r0 + n);
            if (full) {
                uint16_t* sr[8];
                __m512 vr2[8];
                for (int r = 0; r < 8; r++) {
                    const uint16_t* sx = reinterpret_cast<const uint16_t*>(x + (size_t)(base_r + r) * D);
                    sr[r] = reinterpret_cast<uint16_t*>(resid + (size_t)(base_r + r) * D);
                    __m512 ss1 = _mm512_setzero_ps();
                    for (uint32_t k = 0; k < D; k += 16) { __m512 v = load_bf16_16(sx + k); ss1 = _mm512_fmadd_ps(v, v, ss1); }
                    const __m512 vr1 = _mm512_set1_ps(1.0f / std::sqrt(_mm512_reduce_add_ps(ss1) * inv_D + 1e-6f));
                    __m512 ss2 = _mm512_setzero_ps();
                    for (uint32_t k = 0; k < D; k += 16) {
                        __m512 nx = _mm512_mul_ps(_mm512_mul_ps(load_bf16_16(sx + k), vr1), load_bf16_16(wn + k));
                        __m512 nr = _mm512_mul_ps(_mm512_add_ps(load_bf16_16(sr[r] + k), nx), vsc);
                        store_bf16_16(sr[r] + k, nr);
                        __m512 nrb = load_bf16_16(sr[r] + k);
                        ss2 = _mm512_fmadd_ps(nrb, nrb, ss2);
                    }
                    vr2[r] = _mm512_set1_ps(1.0f / std::sqrt(_mm512_reduce_add_ps(ss2) * inv_D + 1e-6f));
                }
                uint8_t* d = gdst;
                for (uint32_t kt = 0; kt < kt_n; kt += 2, d += 2 * TILE_BYTES) {
                    const uint32_t k = kt * 8;
                    const __m512 vw = load_bf16_16(wi + k);
                    for (int r = 0; r < 8; r++)
                        pack16_f32(_mm512_mul_ps(_mm512_mul_ps(load_bf16_16(sr[r] + k), vr2[r]), vw),
                                   d + r * 9, d + TILE_BYTES + r * 9);
                }
            } else {
                std::memset(gdst, 0, grp_bytes);
                for (int r = 0; r < 8; r++) {
                    const int row = base_r + r;
                    if (row < r0 || row >= r0 + n) continue;
                    const uint16_t* sx = reinterpret_cast<const uint16_t*>(x + (size_t)row * D);
                    uint16_t* sr = reinterpret_cast<uint16_t*>(resid + (size_t)row * D);
                    __m512 ss1 = _mm512_setzero_ps();
                    for (uint32_t k = 0; k < D; k += 16) { __m512 v = load_bf16_16(sx + k); ss1 = _mm512_fmadd_ps(v, v, ss1); }
                    const __m512 vr1 = _mm512_set1_ps(1.0f / std::sqrt(_mm512_reduce_add_ps(ss1) * inv_D + 1e-6f));
                    __m512 ss2 = _mm512_setzero_ps();
                    for (uint32_t k = 0; k < D; k += 16) {
                        __m512 nx = _mm512_mul_ps(_mm512_mul_ps(load_bf16_16(sx + k), vr1), load_bf16_16(wn + k));
                        __m512 nr = _mm512_mul_ps(_mm512_add_ps(load_bf16_16(sr + k), nx), vsc);
                        store_bf16_16(sr + k, nr);
                        __m512 nrb = load_bf16_16(sr + k);
                        ss2 = _mm512_fmadd_ps(nrb, nrb, ss2);
                    }
                    const __m512 vr2 = _mm512_set1_ps(1.0f / std::sqrt(_mm512_reduce_add_ps(ss2) * inv_D + 1e-6f));
                    uint8_t* d = gdst + (size_t)r * 9;
                    for (uint32_t kt = 0; kt < kt_n; kt += 2, d += 2 * TILE_BYTES) {
                        const uint32_t k = kt * 8;
                        pack16_f32(_mm512_mul_ps(_mm512_mul_ps(load_bf16_16(sr + k), vr2), load_bf16_16(wi + k)), d, d + TILE_BYTES);
                    }
                }
            }
        }
    });
}
inline void pli_post_and_pack_next_qkv(bf16* resid, const bf16* x, const bf16* w_norm, float layer_scale,
                                       uint8_t* x_next_dst, const bf16* w_next_in,
                                       int rows, int r0, int n, uint32_t D) {
    pli_post_and_pack_next_qkv_range(resid, x, w_norm, layer_scale, x_next_dst, w_next_in, 0, rows, r0, n, D);
}

/// Fused PLI epilogue: residual = (residual + RMSNorm(pli_up_out, w_pli_norm)) * layer_scale
inline void pli_post_norm_resid_scale(bf16* resid, const bf16* x, const bf16* w_norm, float layer_scale,
                                      int r0, int n, uint32_t D) {
    const float inv_D = 1.0f / (float)D;
    const uint16_t* wn = reinterpret_cast<const uint16_t*>(w_norm);
    const __m512 vsc = _mm512_set1_ps(layer_scale);
    prefill_pool().run(n, [&](int64_t a, int64_t b) {
        for (int64_t i = a; i < b; i++) {
            const int row = r0 + (int)i;
            const uint16_t* sx = reinterpret_cast<const uint16_t*>(x + (size_t)row * D);
            uint16_t* sr = reinterpret_cast<uint16_t*>(resid + (size_t)row * D);
            __m512 ss = _mm512_setzero_ps();
            for (uint32_t k = 0; k < D; k += 16) {
                __m512 v = load_bf16_16(sx + k);
                ss = _mm512_fmadd_ps(v, v, ss);
            }
            const __m512 vr = _mm512_set1_ps(1.0f / std::sqrt(_mm512_reduce_add_ps(ss) * inv_D + 1e-6f));
            for (uint32_t k = 0; k < D; k += 16) {
                __m512 nx = _mm512_mul_ps(_mm512_mul_ps(load_bf16_16(sx + k), vr), load_bf16_16(wn + k));
                __m512 nr = _mm512_mul_ps(_mm512_add_ps(load_bf16_16(sr + k), nx), vsc);
                store_bf16_16(sr + k, nr);
            }
        }
    });
}

/// Fused PLI gate * pli_embed[layer_idx] -> pack directly into bfp16 x tiles for rows [row_a, row_b).
inline void pli_mul_and_pack_range(uint8_t* x_dst, const bf16* gate_y, uint32_t gate_pitch,
                                   const bf16* pli_embed_full, int layer_idx, uint32_t num_layers,
                                   int row_a, int row_b, int r0, int n, uint32_t PLI_D) {
    const uint32_t kt_n = PLI_D / 8;
    const size_t grp_bytes = (size_t)kt_n * TILE_BYTES;
    const int g_start = row_a / 8, n_grp = (row_b - row_a) / 8;
    const size_t emb_stride = (size_t)num_layers * PLI_D;
    prefill_pool().run(n_grp, [&](int64_t ga, int64_t gb) {
        for (int64_t gi = ga; gi < gb; gi++) {
            const int64_t g = g_start + gi;
            uint8_t* gdst = x_dst + (size_t)g * grp_bytes;
            const int base_r = (int)(g * 8);
            if (base_r + 8 <= r0 || base_r >= r0 + n) {
                std::memset(gdst, 0, grp_bytes);
                continue;
            }
            for (int r = 0; r < 8; r++) {
                const int row = base_r + r;
                uint8_t* d = gdst + (size_t)r * 9;
                if (row < r0 || row >= r0 + n) {
                    for (uint32_t kt = 0; kt < kt_n; kt++, d += TILE_BYTES) std::memset(d, 0, 9);
                    continue;
                }
                const uint16_t* sg = reinterpret_cast<const uint16_t*>(gate_y + (size_t)row * gate_pitch);
                const uint16_t* se = reinterpret_cast<const uint16_t*>(pli_embed_full + (size_t)row * emb_stride + (size_t)layer_idx * PLI_D);
                for (uint32_t kt = 0; kt < kt_n; kt += 2, d += 2 * TILE_BYTES) {
                    const uint32_t k = kt * 8;
                    pack16_f32(_mm512_mul_ps(load_bf16_16(sg + k), load_bf16_16(se + k)), d, d + TILE_BYTES);
                }
            }
        }
    });
}
inline void pli_mul_and_pack(uint8_t* x_dst, const bf16* gate_y, uint32_t gate_pitch,
                             const bf16* pli_embed_full, int layer_idx, uint32_t num_layers,
                             int rows, int r0, int n, uint32_t PLI_D) {
    pli_mul_and_pack_range(x_dst, gate_y, gate_pitch, pli_embed_full, layer_idx, num_layers, 0, rows, r0, n, PLI_D);
}

/// Fused PLI pre-pass post-processing (only for the `n_non_skip` layers that run full-batch prefill!):
/// pli_embed[row, l, :] = (RMSNorm(pli_down[row, l, :] / sqrt(D), pli_input_norm) + pli_embed[row, l, :]) / sqrt(2)
inline void pli_pre_post(bf16* pli_embed_full, const bf16* pli_down_y, uint32_t down_pitch,
                         const bf16* pli_input_norm, int r0, int n,
                         uint32_t n_non_skip, uint32_t num_layers, uint32_t PLI_D, uint32_t D) {
    const float inv_sqrt_D = 1.0f / std::sqrt((float)D);
    const float inv_sqrt_2 = 1.0f / std::sqrt(2.0f);
    const float inv_P = 1.0f / (float)PLI_D;
    const __m512 v_isd = _mm512_set1_ps(inv_sqrt_D);
    const __m512 v_is2 = _mm512_set1_ps(inv_sqrt_2);
    const uint16_t* wn = reinterpret_cast<const uint16_t*>(pli_input_norm);
    const size_t emb_stride = (size_t)num_layers * PLI_D;
    prefill_pool().run(n, [&](int64_t a, int64_t b) {
        for (int64_t i = a; i < b; i++) {
            const int row = r0 + (int)i;
            const uint16_t* sd_row = reinterpret_cast<const uint16_t*>(pli_down_y + (size_t)row * down_pitch);
            uint16_t* se_row = reinterpret_cast<uint16_t*>(pli_embed_full + (size_t)row * emb_stride);
            for (uint32_t l = 0; l < n_non_skip; l++) {
                const uint16_t* sd = sd_row + (size_t)l * PLI_D;
                uint16_t* se = se_row + (size_t)l * PLI_D;
                __m512 ss = _mm512_setzero_ps();
                for (uint32_t k = 0; k < PLI_D; k += 16) {
                    __m512 v = _mm512_mul_ps(load_bf16_16(sd + k), v_isd);
                    ss = _mm512_fmadd_ps(v, v, ss);
                }
                const __m512 vr = _mm512_set1_ps(1.0f / std::sqrt(_mm512_reduce_add_ps(ss) * inv_P + 1e-6f));
                for (uint32_t k = 0; k < PLI_D; k += 16) {
                    __m512 v = _mm512_mul_ps(_mm512_mul_ps(_mm512_mul_ps(load_bf16_16(sd + k), v_isd), vr), load_bf16_16(wn + k));
                    __m512 r = _mm512_mul_ps(_mm512_add_ps(v, load_bf16_16(se + k)), v_is2);
                    store_bf16_16(se + k, r);
                }
            }
        }
    });
}

/// Pack BF16 prefill-blocked weight (`B_in_K_N_block_col_major_order`, 64x256 blocks) into TEXT_W16 format,
/// padding output rows from `Dout_valid` to `Dout_pad` (multiple of 1024 or 512>=1536) with zeros.
inline void pack_w16_from_prefill_blocked(uint8_t* dst, const bf16* src_blocked,
                                          uint32_t Din, uint32_t Dout_valid, uint32_t Dout_pad) {
    assert(Din % K_SLICE == 0 && Dout_pad % 128 == 0 && Dout_valid <= Dout_pad);
    const uint32_t slices = Din / K_SLICE;
    const uint32_t k_blocks = Din / 256;
    auto read_w = [&](uint32_t row, uint32_t col) -> float {
        if (row >= Dout_valid) return 0.0f;
        const uint32_t nb = row / 64, nr = row % 64;
        const uint32_t kb = col / 256, kr = col % 256;
        const size_t idx = (((size_t)nb * k_blocks + kb) * 64 + nr) * 256 + kr;
        return (float)src_blocked[idx];
    };
    const uint32_t n_groups = Dout_pad / 128;
    prefill_pool().run(n_groups, [&](int64_t p0, int64_t p1) {
        for (int64_t p = p0; p < p1; p++) {
            for (uint32_t s = 0; s < slices; s++) {
                for (uint32_t kh = 0; kh < 2; kh++) {
                    uint8_t* h = dst + (((size_t)p * slices + s) * 2 + kh) * W16_HALF_BYTES;
                    for (uint32_t b = 0; b < 4; b++)
                        for (uint32_t kt = 0; kt < 16; kt++)
                            for (uint32_t j = 0; j < 4; j++)
                                for (uint32_t r = 0; r < 8; r++) {
                                    const uint32_t row = (uint32_t)(128 * p + 32 * b + 8 * j + r);
                                    const uint32_t k   = K_SLICE * s + 128 * kh + 8 * kt;
                                    float v[8];
                                    for (int i = 0; i < 8; i++) v[i] = read_w(row, k + i);
                                    pack_block_scalar(v, h + (((size_t)b * 16 + kt) * 4 + j) * TILE_BYTES + r * 9);
                                }
                    std::memset(h + 4 * 16 * 4 * TILE_BYTES, 0, 128 * sizeof(bf16));
                }
            }
        }
    });
}

// ---- Sequence generators ----

/// SHARE_Q4_1 (act=0, split_x: IT[2*i] -> cols 0..3, IT[2*i+1] -> cols 4..7 for zero-waste 512-col rounds!)
/// and SHARE_Q4_1_GLU (act=7, broadcast x: IT[2*i] -> cols 0..7 for peak GeGLU bandwidth).
inline void gen_q41_seq(npu_sequence* seq, uint32_t rows, uint32_t Din, uint32_t Dout,
                        size_t w_offset, size_t y_offset, int act, size_t x_offset = 0,
                        uint32_t y_pitch = 0, bool x_hid = false) {
    static constexpr npu_tiles IT[8] = {IT0, IT1, IT2, IT3, IT4, IT5, IT6, IT7};
    const bool glu     = (act == 3 || act == 5 || act == 7);
    const bool split_x = false; // broadcast x across all 8 cols (proven zero-hang y-only switch!)
    const bool half    = (Dout % ROUND_N == 512);
    assert(rows % ROUND_M == 0 && Din % K_SLICE == 0);
    assert(Dout % ROUND_N == 0 || (half && !glu && (Dout >= 3 * 512 || (split_x && (rows / ROUND_M) % 2 == 0))));
    if (y_pitch == 0) y_pitch = Dout;
    const uint32_t slices       = Din / K_SLICE;
    const uint32_t pair_words   = 2 * QW_BLOCK_WORDS; // 2560 = 8 * 320
    const uint32_t pair_all_k   = slices * pair_words;
    const uint32_t x_row8_words = Din / 8 * TILE_BYTES / 4;

    seq->clear_cmds();
    for (int row = 2; row < 6; row++)
        for (uint32_t col = 0; col < 8; col++) {
            seq->rtp_write(get_tile(row, col), K_DIV_K_ADDR, slices);
            seq->rtp_write(get_tile(row, col), ACT_ADDR, act);
        }

    uint32_t round = 0;
    auto emit = [&](uint32_t rm_lo, uint32_t rm_hi, auto pair, uint32_t pair_step, auto col) {
        const uint32_t bd_offset = (round % 2) * 8;
        const npu_bd_id y_bd = npu_bd_id(0 + bd_offset), x_bd = npu_bd_id(1 + bd_offset),
                        w_bd = npu_bd_id(2 + bd_offset);
        for (uint32_t c = 0; c < 8; c++) {
            const uint32_t rm_c = (c < 4) ? rm_lo : rm_hi;
            const uint32_t w_word = (uint32_t)(w_offset / 4) + pair(c) * pair_all_k;
            seq->npu_dma_memcpy_nd(4, 2, MM2S, IT[c], w_bd, it_channel_1,
                {0, 0, 0, w_word}, {slices, 2, 8, pair_words / 8}, {pair_words, pair_step * pair_all_k, pair_words / 8, 1},
                -1, 0, false, aggressive_cache);
            const uint32_t a = c / 2, ycol = col(2 * a) + 256 * (a % 2);
            if (act == 7) {
                const uint32_t region = (2 * rm_c + c % 2) * (Dout / 512) + ycol / 512;
                const uint32_t y_word = (uint32_t)(y_offset / 2) + region * (HID_REGION_BYTES_S / 4) + (a % 2) * (HID_REGION_BYTES_S / 8);
                seq->npu_dma_memcpy_nd(4, 0, S2MM, IT[c], y_bd, it_channel_0,
                    {0, 0, 0, y_word}, {1, 72, 4, 32}, {0, 32, HID_REGION_BYTES_S / 32, 1}, -1, 0, true);
            } else {
                const uint32_t y_elem = (uint32_t)y_offset + (ROUND_M * rm_c + 256 * (c % 2)) * y_pitch + ycol;
                seq->npu_dma_memcpy_nd(2, 0, S2MM, IT[c], y_bd, it_channel_0,
                    {0, 0, 0, y_elem}, {1, 1, 256, 256}, {0, 0, y_pitch, 1}, -1, 0, true);
            }
        }
        for (uint32_t i = 0; i < 4; i++) {
            auto send_x = [&](npu_tiles it_tile, uint32_t rm_x) {
                if (x_hid) {
                    const uint32_t x_word = (uint32_t)(x_offset / 4) + (2 * rm_x + i / 2) * slices * (HID_REGION_BYTES_S / 4) + (i % 2) * (HID_REGION_BYTES_S / 8);
                    seq->npu_dma_memcpy_nd(4, 1, MM2S, it_tile, x_bd, it_channel_0,
                        {0, 0, 0, x_word}, {slices, 32, 4, 4 * TILE_BYTES / 4}, {HID_REGION_BYTES_S / 4, 4 * TILE_BYTES / 4, HID_REGION_BYTES_S / 32, 1});
                } else {
                    const uint32_t x_word = (uint32_t)(x_offset / 4) + (64 * rm_x + 32 * (i / 2)) * x_row8_words + (i % 2) * (16 * TILE_BYTES / 4);
                    seq->npu_dma_memcpy_nd(4, 1, MM2S, it_tile, x_bd, it_channel_0,
                        {0, 0, 0, x_word}, {1, slices, 32, 16 * TILE_BYTES / 4}, {0, 32 * TILE_BYTES / 4, x_row8_words, 1});
                }
            };
            send_x(IT[2 * i], rm_lo);
            if (split_x) send_x(IT[2 * i + 1], rm_hi);
        }
        if (round > 0)
            for (uint32_t c = 0; c < 8; c++)
                seq->npu_dma_wait(IT[c], S2MM, it_channel_0);
        round++;
    };

    const uint32_t rounds_m = rows / ROUND_M, rounds_n = Dout / ROUND_N;
    const uint32_t col0 = half ? 512 : 0, pair0 = half ? 8 : 0;
    if (split_x && half && (rounds_m % 2 == 0)) {
        for (uint32_t r = 0; r < rounds_m; r += 2) {
            emit(r, r + 1, [](uint32_t c) { return 2 * (c % 4); }, 1, [](uint32_t) { return 0u; });
            for (uint32_t rm = r; rm < r + 2; rm++)
                for (uint32_t rn = 0; rn < rounds_n; rn++)
                    emit(rm, rm, [&](uint32_t c) { return pair0 + 16 * rn + 2 * c; }, 1,
                         [&](uint32_t c) { return col0 + ROUND_N * rn + 512 * (c / 4); });
        }
    } else {
        for (uint32_t rm = 0; rm < rounds_m; rm++) {
            if (half)
                emit(rm, rm, [](uint32_t c) { return 2 * (c % 4); }, 1, [](uint32_t c) { return c < 4 ? 0u : 1024u; });
            for (uint32_t rn = 0; rn < rounds_n; rn++) {
                if (glu)
                    emit(rm, rm, [&](uint32_t c) { return 16 * rn + c; }, 8, [&](uint32_t c) { return ROUND_N * rn + 512 * (c / 4); });
                else
                    emit(rm, rm, [&](uint32_t c) { return pair0 + 16 * rn + 2 * c; }, 1,
                         [&](uint32_t c) { return col0 + ROUND_N * rn + 512 * (c / 4); });
            }
        }
    }
    for (uint32_t c = 0; c < 8; c++)
        seq->npu_dma_wait(IT[c], S2MM, it_channel_0);
    seq->cmds2seq();
}

/// TEXT_W16 sequence generator (non-share: 128 rows x 512 cols per memtile).
inline void gen_w16_seq(npu_sequence* seq, uint32_t rows, uint32_t Din, uint32_t Dout,
                        size_t w_offset, size_t y_offset, int act, size_t x_offset = 0, uint32_t y_pitch = 0) {
    static constexpr npu_tiles IT[8] = {IT0, IT1, IT2, IT3, IT4, IT5, IT6, IT7};
    const bool half = (Dout % ROUND_N == 512);
    assert(rows % ROUND_M == 0 && Din % K_SLICE == 0);
    assert(Dout % ROUND_N == 0 || (half && Dout >= 3 * 512));
    if (y_pitch == 0) y_pitch = Dout;
    const uint32_t slices       = Din / K_SLICE;
    const uint32_t slice_words  = 2 * W16_HALF_BYTES / 4; // 9344 = 16 * 584
    const uint32_t x_row8_words = Din / 8 * TILE_BYTES / 4;

    seq->clear_cmds();
    for (int row = 2; row < 6; row++)
        for (uint32_t col = 0; col < 8; col++) {
            seq->rtp_write(get_tile(row, col), K_DIV_K_ADDR, slices);
            seq->rtp_write(get_tile(row, col), ACT_ADDR, act);
        }

    uint32_t round = 0;
    auto emit = [&](uint32_t rm, auto pair, auto col) {
        const uint32_t bd_offset = (round % 2) * 8;
        const npu_bd_id y_bd = npu_bd_id(0 + bd_offset), x_bd = npu_bd_id(1 + bd_offset),
                        w_bd = npu_bd_id(2 + bd_offset);
        for (uint32_t c = 0; c < 8; c++) {
            const uint32_t group  = pair(c) / 2;
            const uint32_t w_word = (uint32_t)(w_offset / 4) + group * slices * slice_words;
            seq->npu_dma_memcpy_nd(4, 2, MM2S, IT[c], w_bd, it_channel_1,
                {0, 0, 0, w_word}, {1, slices, 16, slice_words / 16}, {0, slice_words, slice_words / 16, 1},
                -1, 0, false, aggressive_cache);
            const uint32_t y_elem = (uint32_t)y_offset + (ROUND_M * rm + 128 * (c % 4)) * y_pitch + col(c);
            seq->npu_dma_memcpy_nd(2, 0, S2MM, IT[c], y_bd, it_channel_0,
                {0, 0, 0, y_elem}, {1, 1, 128, 512}, {0, 0, y_pitch, 1}, -1, 0, true);
        }
        for (uint32_t i = 0; i < 4; i++) {
            const uint32_t x_word = (uint32_t)(x_offset / 4) + (64 * rm + 16 * i) * x_row8_words;
            seq->npu_dma_memcpy_nd(4, 1, MM2S, IT[2 * i], x_bd, it_channel_0,
                {0, 0, 0, x_word}, {1, slices, 16, 32 * TILE_BYTES / 4}, {0, 32 * TILE_BYTES / 4, x_row8_words, 1});
        }
        if (round > 0)
            for (uint32_t c = 0; c < 8; c++)
                seq->npu_dma_wait(IT[c], S2MM, it_channel_0);
        round++;
    };

    const uint32_t rounds_m = rows / ROUND_M, rounds_n = Dout / ROUND_N;
    const uint32_t col0 = half ? 512 : 0, pair0 = half ? 8 : 0;
    for (uint32_t rm = 0; rm < rounds_m; rm++) {
        if (half)
            emit(rm, [](uint32_t c) { return 2 * (c % 4); }, [](uint32_t c) { return c < 4 ? 0u : 1024u; });
        for (uint32_t rn = 0; rn < rounds_n; rn++)
            emit(rm, [&](uint32_t c) { return pair0 + 16 * rn + 2 * c; },
                 [&](uint32_t c) { return col0 + ROUND_N * rn + 512 * (c / 4); });
    }
    for (uint32_t c = 0; c < 8; c++)
        seq->npu_dma_wait(IT[c], S2MM, it_channel_0);
    seq->cmds2seq();
}

/// 4-KV-shim 2-head-per-core SWA attention sequence (ALL 8 Q heads in 1 single KV pass!).
inline void gen_swa_kv4_seq(npu_sequence* seq, const gemma4e_desc* desc, uint32_t MAX_L,
                            uint32_t L_begin, uint32_t L_end) {
    const int lc = 16;
    npu_tiles IT[4][2] = {{IT0, IT1}, {IT2, IT3}, {IT4, IT5}, {IT6, IT7}};
    assert(L_begin % (lc * 8) == 0 && L_end % (lc * 8) == 0);
    const int using_window_size = desc->SLIDING_LENGTH;
    const int Heads = desc->num_attention_heads;
    const int GQA   = desc->num_attention_heads / desc->num_kv_heads;
    const int Num_kv = desc->num_kv_heads;
    const int DH    = desc->SWA_DH;
    const uint32_t KV_CACHE_SIZE = (desc->SWA_DK + desc->SWA_DV) * MAX_L;
    seq->clear_cmds();

    for (int row = 2; row < 6; row++)
        for (int col = 0; col < 8; col++) {
            npu_tiles tile = get_tile(row, col);
            seq->rtp_write(tile, 61568, L_begin);
            seq->rtp_write(tile, 11904, L_end);
            seq->rtp_write(tile, 61600, using_window_size);
        }

    const int all_data_size  = L_end - L_begin;
    const int data_per_round = lc * 8;
    const int down_rounds    = (all_data_size + data_per_round - 1) / data_per_round;
    const int num_cu = 4;

    for (int head = 0; head < Heads / (num_cu * 2); head++) {
        for (int round = 0; round < down_rounds; round++) {
            const int Lq_current = L_begin + round * data_per_round;
            const int kv_begin   = (Lq_current - using_window_size > 0) ? (Lq_current - using_window_size) : 0;
            const int kv_length  = Lq_current - kv_begin + data_per_round;
            const int bd_offset  = (round % 2) * 8;

            for (int cu = 0; cu < num_cu; cu++) {
                const int h0 = (head * num_cu + cu) * 2;
                const int h1 = h0 + 1;
                // Receive O for head h0 (bd+0) then head h1 (bd+5)
                for (int col = 0; col < 2; col++) {
                    const size_t y0 = (size_t)h0 * DH + (size_t)(round * data_per_round + col * lc * 4) * DH * Heads;
                    const size_t y1 = (size_t)h1 * DH + (size_t)(round * data_per_round + col * lc * 4) * DH * Heads;
                    seq->npu_dma_memcpy_nd(2, 0, S2MM, IT[cu][col], (npu_bd_id)(bd_offset + 0), it_channel_0,
                        {0, 0, 0, (uint32_t)y0}, {1, (uint32_t)(lc * 4), (uint32_t)(DH / 8), 8},
                        {0, (uint32_t)(DH * Heads), 8, 1}, -1, 0, true);
                    seq->npu_dma_memcpy_nd(2, 0, S2MM, IT[cu][col], (npu_bd_id)(bd_offset + 5), it_channel_0,
                        {0, 0, 0, (uint32_t)y1}, {1, (uint32_t)(lc * 4), (uint32_t)(DH / 8), 8},
                        {0, (uint32_t)(DH * Heads), 8, 1}, -1, 0, true);
                }
                // Send Q for head h0 (bd+1, bd+2) then head h1 (bd+6, bd+7)
                const size_t q00 = (size_t)h0 * DH + (size_t)(round * data_per_round) * DH * Heads;
                const size_t q01 = (size_t)h0 * DH + (size_t)(round * data_per_round + lc * 4) * DH * Heads;
                const size_t q10 = (size_t)h1 * DH + (size_t)(round * data_per_round) * DH * Heads;
                const size_t q11 = (size_t)h1 * DH + (size_t)(round * data_per_round + lc * 4) * DH * Heads;
                seq->npu_dma_memcpy_nd(2, 1, MM2S, IT[cu][0], (npu_bd_id)(bd_offset + 1), it_channel_0,
                    {0, 0, 0, (uint32_t)q00}, {1, (uint32_t)(lc * 4), (uint32_t)(DH / 8), 8},
                    {0, (uint32_t)(DH * Heads), 8, 1}, -1, 0, false);
                seq->npu_dma_memcpy_nd(2, 1, MM2S, IT[cu][0], (npu_bd_id)(bd_offset + 2), it_channel_1,
                    {0, 0, 0, (uint32_t)q01}, {1, (uint32_t)(lc * 4), (uint32_t)(DH / 8), 8},
                    {0, (uint32_t)(DH * Heads), 8, 1}, -1, 0, false);
                seq->npu_dma_memcpy_nd(2, 1, MM2S, IT[cu][0], (npu_bd_id)(bd_offset + 6), it_channel_0,
                    {0, 0, 0, (uint32_t)q10}, {1, (uint32_t)(lc * 4), (uint32_t)(DH / 8), 8},
                    {0, (uint32_t)(DH * Heads), 8, 1}, -1, 0, false);
                seq->npu_dma_memcpy_nd(2, 1, MM2S, IT[cu][0], (npu_bd_id)(bd_offset + 7), it_channel_1,
                    {0, 0, 0, (uint32_t)q11}, {1, (uint32_t)(lc * 4), (uint32_t)(DH / 8), 8},
                    {0, (uint32_t)(DH * Heads), 8, 1}, -1, 0, false);

                // KV4: stream K & V ONCE for both h0 and h1 via IT[cu][1]
                const int kv_head = h0 / GQA;
                const int kv_chunk_offset = kv_head / Num_kv;
                const int kv_head_in_chunk = kv_head % Num_kv;
                const size_t base_k = (size_t)kv_chunk_offset * MAX_L * DH * Num_kv + (size_t)kv_head_in_chunk * DH + (size_t)kv_begin * DH * Num_kv;
                if (kv_length <= 1024 * 128) {
                    seq->npu_dma_memcpy_nd(2, 2, MM2S, IT[cu][1], (npu_bd_id)(bd_offset + 3), it_channel_0,
                        {0, 0, 0, (uint32_t)base_k}, {1, (uint32_t)(kv_length / 128), 128, (uint32_t)DH},
                        {0, (uint32_t)(128 * DH * Num_kv), (uint32_t)(DH * Num_kv), 1}, -1, 0, false, aggressive_cache);
                    seq->npu_dma_memcpy_nd(2, 2, MM2S, IT[cu][1], (npu_bd_id)(bd_offset + 4), it_channel_1,
                        {0, 0, 0, (uint32_t)(base_k + KV_CACHE_SIZE / 2)}, {1, (uint32_t)(kv_length / 128), 128, (uint32_t)DH},
                        {0, (uint32_t)(128 * DH * Num_kv), (uint32_t)(DH * Num_kv), 1}, -1, 0, false, aggressive_cache);
                } else {
                    const int rem = kv_length - 1024 * 128;
                    seq->npu_dma_memcpy_nd(2, 2, MM2S, IT[cu][1], (npu_bd_id)(bd_offset + 3), it_channel_0,
                        {0, 0, 0, (uint32_t)base_k}, {1, 1024, 128, (uint32_t)DH},
                        {0, (uint32_t)(128 * DH * Num_kv), (uint32_t)(DH * Num_kv), 1}, -1, 0, false, aggressive_cache);
                    seq->npu_dma_memcpy_nd(2, 2, MM2S, IT[cu][1], (npu_bd_id)(bd_offset + 4), it_channel_1,
                        {0, 0, 0, (uint32_t)(base_k + KV_CACHE_SIZE / 2)}, {1, 1024, 128, (uint32_t)DH},
                        {0, (uint32_t)(128 * DH * Num_kv), (uint32_t)(DH * Num_kv), 1}, -1, 0, false, aggressive_cache);
                    seq->npu_dma_memcpy_nd(2, 2, MM2S, IT[cu][1], (npu_bd_id)(bd_offset + 6), it_channel_0,
                        {0, 0, 0, (uint32_t)(base_k + (size_t)1024 * 128 * DH * Num_kv)},
                        {1, (uint32_t)(rem / 128), 128, (uint32_t)DH},
                        {0, (uint32_t)(128 * DH * Num_kv), (uint32_t)(DH * Num_kv), 1}, -1, 0, false, aggressive_cache);
                    seq->npu_dma_memcpy_nd(2, 2, MM2S, IT[cu][1], (npu_bd_id)(bd_offset + 7), it_channel_1,
                        {0, 0, 0, (uint32_t)(base_k + KV_CACHE_SIZE / 2 + (size_t)1024 * 128 * DH * Num_kv)},
                        {1, (uint32_t)(rem / 128), 128, (uint32_t)DH},
                        {0, (uint32_t)(128 * DH * Num_kv), (uint32_t)(DH * Num_kv), 1}, -1, 0, false, aggressive_cache);
                }
            }
            if (round > 0)
                for (int cu = 0; cu < num_cu; cu++)
                    for (int col = 0; col < 2; col++) {
                        seq->npu_dma_wait(IT[cu][col], S2MM, it_channel_0);
                        seq->npu_dma_wait(IT[cu][col], S2MM, it_channel_0);
                    }
        }
        for (int cu = 0; cu < num_cu; cu++)
            for (int col = 0; col < 2; col++) {
                seq->npu_dma_wait(IT[cu][col], S2MM, it_channel_0);
                seq->npu_dma_wait(IT[cu][col], S2MM, it_channel_0);
            }
    }
    seq->cmds2seq();
}

/// 4-KV-shim 2-head-per-core Global attention sequence (lk_mt=64, 4 CUs x 2 heads = ALL 8 Q heads in 1 single pass!).
inline void gen_mha_kv2_seq(npu_sequence* seq, const gemma4e_desc* desc, uint32_t MAX_L,
                            uint32_t L_begin, uint32_t L_end) {
    const int lc = 8;
    npu_tiles IT[4][2] = {{IT0, IT1}, {IT2, IT3}, {IT4, IT5}, {IT6, IT7}};
    assert(L_begin % (lc * 8) == 0 && L_end % (lc * 8) == 0);
    const int using_window_size = L_end;
    const int Heads = desc->num_attention_heads;
    const int GQA   = desc->num_attention_heads / desc->num_kv_heads;
    const int Num_kv = desc->num_kv_heads;
    const int DH    = desc->DH;
    const uint32_t KV_CACHE_SIZE = (desc->DK + desc->DV) * MAX_L;
    seq->clear_cmds();

    for (int row = 2; row < 6; row++)
        for (int col = 0; col < 8; col++) {
            npu_tiles tile = get_tile(row, col);
            seq->rtp_write(tile, 58496, L_begin);
            seq->rtp_write(tile, 11520, L_end);
            seq->rtp_write(tile, 58528, using_window_size);
        }

    const int all_data_size  = L_end - L_begin;
    const int data_per_round = lc * 8; // 64 Q rows per CU per round
    const int down_rounds    = (all_data_size + data_per_round - 1) / data_per_round;
    const int num_cu = 4;

    for (int head = 0; head < Heads / (num_cu * 2); head++) {
        for (int round = 0; round < down_rounds; round++) {
            const int Lq_current = L_begin + round * data_per_round;
            const int kv_begin   = (Lq_current - using_window_size > 0) ? (Lq_current - using_window_size) : 0;
            const int kv_length  = Lq_current - kv_begin + data_per_round;
            const int bd_offset  = (round % 2) * 8;

            for (int cu = 0; cu < num_cu; cu++) {
                const int h0 = (head * num_cu + cu) * 2;
                const int h1 = h0 + 1;
                for (int col = 0; col < 2; col++) {
                    const size_t y0 = (size_t)h0 * DH + (size_t)(round * data_per_round + col * lc * 4) * DH * Heads;
                    const size_t y1 = (size_t)h1 * DH + (size_t)(round * data_per_round + col * lc * 4) * DH * Heads;
                    seq->npu_dma_memcpy_nd(2, 0, S2MM, IT[cu][col], (npu_bd_id)(bd_offset + 0), it_channel_0,
                        {0, 0, 0, (uint32_t)y0}, {1, (uint32_t)(lc * 4), (uint32_t)(DH / 8), 8},
                        {0, (uint32_t)(DH * Heads), 8, 1}, -1, 0, true);
                    seq->npu_dma_memcpy_nd(2, 0, S2MM, IT[cu][col], (npu_bd_id)(bd_offset + 5), it_channel_0,
                        {0, 0, 0, (uint32_t)y1}, {1, (uint32_t)(lc * 4), (uint32_t)(DH / 8), 8},
                        {0, (uint32_t)(DH * Heads), 8, 1}, -1, 0, true);
                }
                const size_t q00 = (size_t)h0 * DH + (size_t)(round * data_per_round) * DH * Heads;
                const size_t q01 = (size_t)h0 * DH + (size_t)(round * data_per_round + lc * 4) * DH * Heads;
                const size_t q10 = (size_t)h1 * DH + (size_t)(round * data_per_round) * DH * Heads;
                const size_t q11 = (size_t)h1 * DH + (size_t)(round * data_per_round + lc * 4) * DH * Heads;
                seq->npu_dma_memcpy_nd(2, 1, MM2S, IT[cu][0], (npu_bd_id)(bd_offset + 1), it_channel_0,
                    {0, 0, 0, (uint32_t)q00}, {1, (uint32_t)(lc * 4), (uint32_t)(DH / 8), 8},
                    {0, (uint32_t)(DH * Heads), 8, 1}, -1, 0, false);
                seq->npu_dma_memcpy_nd(2, 1, MM2S, IT[cu][0], (npu_bd_id)(bd_offset + 2), it_channel_1,
                    {0, 0, 0, (uint32_t)q01}, {1, (uint32_t)(lc * 4), (uint32_t)(DH / 8), 8},
                    {0, (uint32_t)(DH * Heads), 8, 1}, -1, 0, false);
                seq->npu_dma_memcpy_nd(2, 1, MM2S, IT[cu][0], (npu_bd_id)(bd_offset + 6), it_channel_0,
                    {0, 0, 0, (uint32_t)q10}, {1, (uint32_t)(lc * 4), (uint32_t)(DH / 8), 8},
                    {0, (uint32_t)(DH * Heads), 8, 1}, -1, 0, false);
                seq->npu_dma_memcpy_nd(2, 1, MM2S, IT[cu][0], (npu_bd_id)(bd_offset + 7), it_channel_1,
                    {0, 0, 0, (uint32_t)q11}, {1, (uint32_t)(lc * 4), (uint32_t)(DH / 8), 8},
                    {0, (uint32_t)(DH * Heads), 8, 1}, -1, 0, false);

                // KV4: stream K & V in 64-row blocks via IT[cu][1]
                const int kv_head = h0 / GQA;
                const int kv_chunk_offset = kv_head / Num_kv;
                const int kv_head_in_chunk = kv_head % Num_kv;
                const size_t base_k = (size_t)kv_chunk_offset * MAX_L * DH * Num_kv + (size_t)kv_head_in_chunk * DH + (size_t)kv_begin * DH * Num_kv;
                if (kv_length <= 1024 * 64) {
                    seq->npu_dma_memcpy_nd(2, 2, MM2S, IT[cu][1], (npu_bd_id)(bd_offset + 3), it_channel_0,
                        {0, 0, 0, (uint32_t)base_k}, {1, (uint32_t)(kv_length / 64), 64, (uint32_t)DH},
                        {0, (uint32_t)(64 * DH * Num_kv), (uint32_t)(DH * Num_kv), 1}, -1, 0, false, aggressive_cache);
                    seq->npu_dma_memcpy_nd(2, 2, MM2S, IT[cu][1], (npu_bd_id)(bd_offset + 4), it_channel_1,
                        {0, 0, 0, (uint32_t)(base_k + KV_CACHE_SIZE / 2)}, {1, (uint32_t)(kv_length / 64), 64, (uint32_t)DH},
                        {0, (uint32_t)(64 * DH * Num_kv), (uint32_t)(DH * Num_kv), 1}, -1, 0, false, aggressive_cache);
                } else {
                    const int rem = kv_length - 1024 * 64;
                    seq->npu_dma_memcpy_nd(2, 2, MM2S, IT[cu][1], (npu_bd_id)(bd_offset + 3), it_channel_0,
                        {0, 0, 0, (uint32_t)base_k}, {1, 1024, 64, (uint32_t)DH},
                        {0, (uint32_t)(64 * DH * Num_kv), (uint32_t)(DH * Num_kv), 1}, -1, 0, false, aggressive_cache);
                    seq->npu_dma_memcpy_nd(2, 2, MM2S, IT[cu][1], (npu_bd_id)(bd_offset + 4), it_channel_1,
                        {0, 0, 0, (uint32_t)(base_k + KV_CACHE_SIZE / 2)}, {1, 1024, 64, (uint32_t)DH},
                        {0, (uint32_t)(64 * DH * Num_kv), (uint32_t)(DH * Num_kv), 1}, -1, 0, false, aggressive_cache);
                    seq->npu_dma_memcpy_nd(2, 2, MM2S, IT[cu][1], (npu_bd_id)(bd_offset + 6), it_channel_0,
                        {0, 0, 0, (uint32_t)(base_k + (size_t)1024 * 64 * DH * Num_kv)},
                        {1, (uint32_t)(rem / 64), 64, (uint32_t)DH},
                        {0, (uint32_t)(64 * DH * Num_kv), (uint32_t)(DH * Num_kv), 1}, -1, 0, false, aggressive_cache);
                    seq->npu_dma_memcpy_nd(2, 2, MM2S, IT[cu][1], (npu_bd_id)(bd_offset + 7), it_channel_1,
                        {0, 0, 0, (uint32_t)(base_k + KV_CACHE_SIZE / 2 + (size_t)1024 * 64 * DH * Num_kv)},
                        {1, (uint32_t)(rem / 64), 64, (uint32_t)DH},
                        {0, (uint32_t)(64 * DH * Num_kv), (uint32_t)(DH * Num_kv), 1}, -1, 0, false, aggressive_cache);
                }
            }
            if (round > 0)
                for (int cu = 0; cu < num_cu; cu++)
                    for (int col = 0; col < 2; col++) {
                        seq->npu_dma_wait(IT[cu][col], S2MM, it_channel_0);
                        seq->npu_dma_wait(IT[cu][col], S2MM, it_channel_0);
                    }
        }
        for (int cu = 0; cu < num_cu; cu++)
            for (int col = 0; col < 2; col++) {
                seq->npu_dma_wait(IT[cu][col], S2MM, it_channel_0);
                seq->npu_dma_wait(IT[cu][col], S2MM, it_channel_0);
            }
    }
    seq->cmds2seq();
}

/// Fused QKV split + RoPE/RMSNorm on Q & K + RMSNorm on V + direct write to prefill & decode KV caches
/// for token indices [idx_a, idx_b). When `kv_only` is true, `qkv_in` holds [K | V] (pitch = DK + DV) and Q is skipped.
inline void process_qkv_and_scatter_range(
    const bf16* qkv_in, uint32_t qkv_pitch,
    bf16* q_out,
    bf16* kv_prefill, bf16* kv_decode,
    uint32_t MAX_L, uint32_t sliding_len, bool is_global,
    const bf16* q_norm, const bf16* k_norm,
    const float* cos_tbl, const float* sin_tbl,
    int DH, int DQ, int DK, int DV,
    int L_offset, int L_begin, int L_effective,
    int idx_a, int idx_b, bool kv_only = false, int qkv_row_base = 0)
{
    if (idx_b <= idx_a) return;
    const float inv_DH = 1.0f / (float)DH;
    const uint16_t* qn = reinterpret_cast<const uint16_t*>(q_norm);
    const uint16_t* kn = reinterpret_cast<const uint16_t*>(k_norm);
    const int n_q_heads = DQ / DH;
    const int n_k_heads = DK / DH;
    const int n_v_heads = DV / DH;
    const int half = DH / 2;
    const int k_col_off = kv_only ? 0 : DQ;

    bf16* pk_base = kv_prefill;
    bf16* pv_base = kv_prefill + (size_t)MAX_L * DK;
    bf16* dk_base = kv_decode;
    bf16* dv_base = kv_decode + (size_t)(is_global ? MAX_L : sliding_len) * DK;

    prefill_pool().run(idx_b - idx_a, [&](int64_t a, int64_t b) {
        for (int64_t ii = a; ii < b; ii++) {
            const int idx = idx_a + (int)ii;
            const int row = L_offset + idx;
            const int pos = L_begin + idx;
            const uint16_t* src_row = reinterpret_cast<const uint16_t*>(qkv_in + (size_t)(row - qkv_row_base) * qkv_pitch);
            const float* cs = cos_tbl + (size_t)idx * half;
            const float* sn = sin_tbl + (size_t)idx * half;

            // 2-pass register-only RMSNorm + RoPE (no tmp[512] stack store/reload!)
            auto rope_rms_head = [&](const uint16_t* s, uint16_t* d, const uint16_t* nw) {
                __m512 ss = _mm512_setzero_ps();
                for (int k = 0; k < DH; k += 16) {
                    __m512 v = load_bf16_16(s + k);
                    ss = _mm512_fmadd_ps(v, v, ss);
                }
                const __m512 vr = _mm512_set1_ps(1.0f / std::sqrt(_mm512_reduce_add_ps(ss) * inv_DH + 1e-6f));
                for (int k = 0; k < half; k += 16) {
                    __m512 x0 = _mm512_mul_ps(_mm512_mul_ps(load_bf16_16(s + k),        vr), load_bf16_16(nw + k));
                    __m512 x1 = _mm512_mul_ps(_mm512_mul_ps(load_bf16_16(s + half + k), vr), load_bf16_16(nw + half + k));
                    __m512 c  = _mm512_loadu_ps(cs + k);
                    __m512 si = _mm512_loadu_ps(sn + k);
                    store_bf16_16(d + k,        _mm512_fnmadd_ps(x1, si, _mm512_mul_ps(x0, c)));
                    store_bf16_16(d + half + k, _mm512_fmadd_ps(x0, si, _mm512_mul_ps(x1, c)));
                }
            };

            if (!kv_only) {
                uint16_t* qd = reinterpret_cast<uint16_t*>(q_out + (size_t)row * DQ);
                for (int h = 0; h < n_q_heads; h++)
                    rope_rms_head(src_row + h * DH, qd + h * DH, qn);
            }

            const bool write_dec = is_global || (pos >= L_begin + L_effective - (int)sliding_len);
            const int d_pos = is_global ? pos : (pos % (int)sliding_len);
            uint16_t* pk = reinterpret_cast<uint16_t*>(pk_base + (size_t)pos * DK);
            uint16_t* dk = reinterpret_cast<uint16_t*>(dk_base + (size_t)d_pos * DK);
            for (int h = 0; h < n_k_heads; h++) {
                rope_rms_head(src_row + k_col_off + h * DH, pk + h * DH, kn);
                if (write_dec) std::memcpy(dk + h * DH, pk + h * DH, (size_t)DH * sizeof(bf16));
            }

            uint16_t* pv = reinterpret_cast<uint16_t*>(pv_base + (size_t)pos * DV);
            uint16_t* dv = reinterpret_cast<uint16_t*>(dv_base + (size_t)d_pos * DV);
            for (int h = 0; h < n_v_heads; h++) {
                const uint16_t* sv = src_row + k_col_off + DK + h * DH;
                __m512 ss = _mm512_setzero_ps();
                for (int k = 0; k < DH; k += 16) {
                    __m512 v = load_bf16_16(sv + k);
                    ss = _mm512_fmadd_ps(v, v, ss);
                }
                const __m512 vr = _mm512_set1_ps(1.0f / std::sqrt(_mm512_reduce_add_ps(ss) * inv_DH + 1e-6f));
                for (int k = 0; k < DH; k += 16) {
                    __m512 v = _mm512_mul_ps(load_bf16_16(sv + k), vr);
                    store_bf16_16(pv + h * DH + k, v);
                }
                if (write_dec) std::memcpy(dv + h * DH, pv + h * DH, (size_t)DH * sizeof(bf16));
            }
        }
    });
}
inline void process_qkv_and_scatter(
    const bf16* qkv_in, uint32_t qkv_pitch, bf16* q_out, bf16* kv_prefill, bf16* kv_decode,
    uint32_t MAX_L, uint32_t sliding_len, bool is_global, const bf16* q_norm, const bf16* k_norm,
    const float* cos_tbl, const float* sin_tbl, int DH, int DQ, int DK, int DV,
    int L_offset, int L_begin, int L_effective)
{
    process_qkv_and_scatter_range(qkv_in, qkv_pitch, q_out, kv_prefill, kv_decode, MAX_L, sliding_len,
                                  is_global, q_norm, k_norm, cos_tbl, sin_tbl, DH, DQ, DK, DV,
                                  L_offset, L_begin, L_effective, 0, L_effective, false);
}

#if defined(_MSC_VER) && !defined(__clang__)
#include <intrin.h>
#define GEMMA4E_BF16_FN
inline bool cpu_has_avx512_bf16() {
    int r[4];
    __cpuid(r, 0);
    if (r[0] < 7) return false;
    __cpuid(r, 1);
    if (!(r[2] & (1 << 27))) return false;
    if ((_xgetbv(0) & 0xE6) != 0xE6) return false;
    __cpuidex(r, 7, 1);
    return (r[0] & (1 << 5)) != 0; // AVX512_BF16: EAX bit 5 of leaf 7 subleaf 1
}
#else
#define GEMMA4E_BF16_FN __attribute__((target("avx512f,avx512bw,avx512vl,avx512bf16")))
inline bool cpu_has_avx512_bf16() {
    return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") &&
           __builtin_cpu_supports("avx512vl") && __builtin_cpu_supports("avx512bf16");
}
#endif

/// Pack prefill-blocked BF16 weight [N, K] into [N/32, K/2, 32, 2] for _mm512_dpbf16_ps.
inline void pack_bf16_dp_from_prefill_blocked(uint16_t* dst, const bf16* src_blocked, uint32_t Din, uint32_t Dout) {
    const uint32_t k_blocks = Din / 256;
    auto read_u16 = [&](uint32_t row, uint32_t col) -> uint16_t {
        const uint32_t nb = row / 64, nr = row % 64;
        const uint32_t kb = col / 256, kr = col % 256;
        uint16_t u;
        std::memcpy(&u, &src_blocked[(((size_t)nb * k_blocks + kb) * 64 + nr) * 256 + kr], 2);
        return u;
    };
    const uint32_t nb32 = Dout / 32;
    for (uint32_t b = 0; b < nb32; b++) {
        uint16_t* bp = dst + (size_t)b * (Din / 2) * 64;
        for (uint32_t k2 = 0; k2 < Din / 2; k2++, bp += 64) {
            for (uint32_t j = 0; j < 16; j++) {
                bp[2 * j + 0]      = read_u16(b * 32 + j,      2 * k2);
                bp[2 * j + 1]      = read_u16(b * 32 + j,      2 * k2 + 1);
                bp[32 + 2 * j + 0] = read_u16(b * 32 + 16 + j, 2 * k2);
                bp[32 + 2 * j + 1] = read_u16(b * 32 + 16 + j, 2 * k2 + 1);
            }
        }
    }
}

/// Fast fused CPU AVX512_BF16 PLI + post-PLI norm + residual + scale + next-layer QKV RMSNorm & bfp16 pack
/// for rows [row_a, row_b) (8-row aligned). Runs overlapped with NPU mlp(h1) / next qkv(h0)!
/// Computes:
///   1. resid += RMSNorm(mlp_y, w_pff)
///   2. gate = gelu_tanh(resid @ W_gate^T) * pli_embed[layer_idx]   ([n, 1536] -> [n, 256])
///   3. up   = gate @ W_up^T                                       ([n, 256]  -> [n, 1536])
///   4. resid = (resid + RMSNorm(up, w_pli_norm)) * layer_scale
///   5. x_next_dst = pack_bfp16(RMSNorm(resid, w_next_in))
/// Fast AVX-512 gelu_pytorch_tanh: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
/// Uses tanh(u) = 1 - 2 / (1 + exp(2u)) via degree-5 minimax exp2f (~1e-6 accuracy, 10x faster than scalar std::tanh).
inline __m512 gelu_tanh_avx512(__m512 x) {
    const __m512 c_s2opi = _mm512_set1_ps(0.7978845608f);
    const __m512 c_beta  = _mm512_set1_ps(0.044715f);
    const __m512 c_2l2e  = _mm512_set1_ps(2.8853900818f); // 2 * log2(e)
    const __m512 c_one   = _mm512_set1_ps(1.0f);
    const __m512 c_half  = _mm512_set1_ps(0.5f);
    const __m512 x2 = _mm512_mul_ps(x, x);
    const __m512 u  = _mm512_mul_ps(c_s2opi, _mm512_fmadd_ps(c_beta, _mm512_mul_ps(x2, x), x));
    // z = clamp(-2 * u * log2(e), -88, 88) so sigmoid(2u) = 1 / (1 + 2^z)
    const __m512 z  = _mm512_max_ps(_mm512_min_ps(_mm512_mul_ps(_mm512_set1_ps(-2.8853900818f), u), _mm512_set1_ps(88.0f)), _mm512_set1_ps(-88.0f));
    const __m512 n  = _mm512_roundscale_ps(z, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m512 f  = _mm512_sub_ps(z, n);
    // 2^f on [-0.5, 0.5]
    __m512 p = _mm512_set1_ps(1.35341679e-3f);
    p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(9.61812910e-3f));
    p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(5.55041086e-2f));
    p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(2.40226507e-1f));
    p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(6.93147180e-1f));
    p = _mm512_fmadd_ps(p, f, c_one);
    const __m512i exp_bits = _mm512_slli_epi32(_mm512_add_epi32(_mm512_cvtps_epi32(n), _mm512_set1_epi32(127)), 23);
    const __m512 exp_neg2u = _mm512_mul_ps(p, _mm512_castsi512_ps(exp_bits));
    // 0.5 * (1 + tanh(u)) = 1 / (1 + exp(-2u))
    (void)c_2l2e; (void)c_half;
    return _mm512_div_ps(x, _mm512_add_ps(c_one, exp_neg2u));
}

GEMMA4E_BF16_FN
inline void cpu_pli_dpbf16_8x32(
    const uint32_t* a0, const uint32_t* a1, const uint32_t* a2, const uint32_t* a3,
    const uint32_t* a4, const uint32_t* a5, const uint32_t* a6, const uint32_t* a7,
    const uint16_t* bp, uint32_t K_half, __m512 out_c[8][2])
{
    __m512 c00 = _mm512_setzero_ps(), c01 = _mm512_setzero_ps();
    __m512 c10 = _mm512_setzero_ps(), c11 = _mm512_setzero_ps();
    __m512 c20 = _mm512_setzero_ps(), c21 = _mm512_setzero_ps();
    __m512 c30 = _mm512_setzero_ps(), c31 = _mm512_setzero_ps();
    __m512 c40 = _mm512_setzero_ps(), c41 = _mm512_setzero_ps();
    __m512 c50 = _mm512_setzero_ps(), c51 = _mm512_setzero_ps();
    __m512 c60 = _mm512_setzero_ps(), c61 = _mm512_setzero_ps();
    __m512 c70 = _mm512_setzero_ps(), c71 = _mm512_setzero_ps();
    for (uint32_t k2 = 0; k2 < K_half; k2++, bp += 64) {
        __m512bh b0 = (__m512bh)_mm512_loadu_si512(bp);
        __m512bh b1 = (__m512bh)_mm512_loadu_si512(bp + 32);
        __m512bh va;
        va = (__m512bh)_mm512_set1_epi32((int)a0[k2]); c00 = _mm512_dpbf16_ps(c00, va, b0); c01 = _mm512_dpbf16_ps(c01, va, b1);
        va = (__m512bh)_mm512_set1_epi32((int)a1[k2]); c10 = _mm512_dpbf16_ps(c10, va, b0); c11 = _mm512_dpbf16_ps(c11, va, b1);
        va = (__m512bh)_mm512_set1_epi32((int)a2[k2]); c20 = _mm512_dpbf16_ps(c20, va, b0); c21 = _mm512_dpbf16_ps(c21, va, b1);
        va = (__m512bh)_mm512_set1_epi32((int)a3[k2]); c30 = _mm512_dpbf16_ps(c30, va, b0); c31 = _mm512_dpbf16_ps(c31, va, b1);
        va = (__m512bh)_mm512_set1_epi32((int)a4[k2]); c40 = _mm512_dpbf16_ps(c40, va, b0); c41 = _mm512_dpbf16_ps(c41, va, b1);
        va = (__m512bh)_mm512_set1_epi32((int)a5[k2]); c50 = _mm512_dpbf16_ps(c50, va, b0); c51 = _mm512_dpbf16_ps(c51, va, b1);
        va = (__m512bh)_mm512_set1_epi32((int)a6[k2]); c60 = _mm512_dpbf16_ps(c60, va, b0); c61 = _mm512_dpbf16_ps(c61, va, b1);
        va = (__m512bh)_mm512_set1_epi32((int)a7[k2]); c70 = _mm512_dpbf16_ps(c70, va, b0); c71 = _mm512_dpbf16_ps(c71, va, b1);
    }
    out_c[0][0] = c00; out_c[0][1] = c01; out_c[1][0] = c10; out_c[1][1] = c11;
    out_c[2][0] = c20; out_c[2][1] = c21; out_c[3][0] = c30; out_c[3][1] = c31;
    out_c[4][0] = c40; out_c[4][1] = c41; out_c[5][0] = c50; out_c[5][1] = c51;
    out_c[6][0] = c60; out_c[6][1] = c61; out_c[7][0] = c70; out_c[7][1] = c71;
}

inline void cpu_pli_fused_and_pack_next_range(
    bf16* resid, const bf16* mlp_y, const bf16* w_pff,
    const uint16_t* w_gate_dp, const uint16_t* w_up_dp,
    const bf16* pli_embed_full, int layer_idx, uint32_t num_layers,
    const bf16* w_pli_norm, float layer_scale,
    uint8_t* x_next_dst, const bf16* w_next_in,
    int row_a, int row_b, int r0, int n, uint32_t D, uint32_t P)
{
    const uint32_t kt_n = D / 8;
    const size_t grp_bytes = (size_t)kt_n * TILE_BYTES;
    const int g_start = row_a / 8, n_grp = (row_b - row_a) / 8;
    const float inv_D = 1.0f / (float)D;
    const uint16_t* wp  = reinterpret_cast<const uint16_t*>(w_pff);
    const uint16_t* wn  = reinterpret_cast<const uint16_t*>(w_pli_norm);
    const uint16_t* wi  = reinterpret_cast<const uint16_t*>(w_next_in);
    const __m512 vsc    = _mm512_set1_ps(layer_scale);
    const size_t emb_stride = (size_t)num_layers * P;
    const uint32_t nb_gate = P / 32;
    const uint32_t nb_up   = D / 32;

    // Each 8-row group fits in L1/L2 cache (4 KB gate_bf16 + 48 KB up_f32)
    prefill_pool().run(n_grp, [&](int64_t ga, int64_t gb) {
        alignas(64) uint16_t gate_bf16[8 * 256];
        alignas(64) float    up_f32[8 * 1536];
        for (int64_t gi = ga; gi < gb; gi++) {
            const int64_t g = g_start + gi;
            uint8_t* gdst = x_next_dst + (size_t)g * grp_bytes;
            const int base_r = (int)(g * 8);
            if (base_r + 8 <= r0 || base_r >= r0 + n) {
                std::memset(gdst, 0, grp_bytes);
                continue;
            }
            uint16_t* sr[8];
            for (int r = 0; r < 8; r++) {
                const int row = base_r + r;
                sr[r] = reinterpret_cast<uint16_t*>(resid + (size_t)row * D);
                if (row < r0 || row >= r0 + n) continue;
                const uint16_t* sx = reinterpret_cast<const uint16_t*>(mlp_y + (size_t)row * D);
                __m512 ss = _mm512_setzero_ps();
                for (uint32_t k = 0; k < D; k += 16) { __m512 v = load_bf16_16(sx + k); ss = _mm512_fmadd_ps(v, v, ss); }
                const __m512 vr = _mm512_set1_ps(1.0f / std::sqrt(_mm512_reduce_add_ps(ss) * inv_D + 1e-6f));
                for (uint32_t k = 0; k < D; k += 16) {
                    __m512 nx = _mm512_mul_ps(_mm512_mul_ps(load_bf16_16(sx + k), vr), load_bf16_16(wp + k));
                    store_bf16_16(sr[r] + k, _mm512_add_ps(load_bf16_16(sr[r] + k), nx));
                }
            }

            for (uint32_t b = 0; b < nb_gate; b++) {
                __m512 cs[8][2];
                cpu_pli_dpbf16_8x32(
                    (const uint32_t*)sr[0], (const uint32_t*)sr[1], (const uint32_t*)sr[2], (const uint32_t*)sr[3],
                    (const uint32_t*)sr[4], (const uint32_t*)sr[5], (const uint32_t*)sr[6], (const uint32_t*)sr[7],
                    w_gate_dp + (size_t)b * (D / 2) * 64, D / 2, cs);
                const uint32_t n0 = b * 32;
                for (int r = 0; r < 8; r++) {
                    const int row = base_r + r;
                    if (row < r0 || row >= r0 + n) {
                        std::memset(gate_bf16 + r * 256 + n0, 0, 32 * 2);
                        continue;
                    }
                    const uint16_t* se = reinterpret_cast<const uint16_t*>(
                        pli_embed_full + (size_t)row * emb_stride + (size_t)layer_idx * P + n0);
                    store_bf16_16(gate_bf16 + r * 256 + n0,      _mm512_mul_ps(gelu_tanh_avx512(cs[r][0]), load_bf16_16(se)));
                    store_bf16_16(gate_bf16 + r * 256 + n0 + 16, _mm512_mul_ps(gelu_tanh_avx512(cs[r][1]), load_bf16_16(se + 16)));
                }
            }

            for (uint32_t b = 0; b < nb_up; b++) {
                __m512 cs[8][2];
                cpu_pli_dpbf16_8x32(
                    (const uint32_t*)(gate_bf16 + 0 * 256), (const uint32_t*)(gate_bf16 + 1 * 256),
                    (const uint32_t*)(gate_bf16 + 2 * 256), (const uint32_t*)(gate_bf16 + 3 * 256),
                    (const uint32_t*)(gate_bf16 + 4 * 256), (const uint32_t*)(gate_bf16 + 5 * 256),
                    (const uint32_t*)(gate_bf16 + 6 * 256), (const uint32_t*)(gate_bf16 + 7 * 256),
                    w_up_dp + (size_t)b * (P / 2) * 64, P / 2, cs);
                const uint32_t n0 = b * 32;
                for (int r = 0; r < 8; r++) {
                    _mm512_store_ps(up_f32 + r * 1536 + n0,      cs[r][0]);
                    _mm512_store_ps(up_f32 + r * 1536 + n0 + 16, cs[r][1]);
                }
            }

            const bool full = (base_r >= r0 && base_r + 8 <= r0 + n);
            __m512 vr2[8];
            for (int r = 0; r < 8; r++) {
                const int row = base_r + r;
                if (row < r0 || row >= r0 + n) continue;
                const float* su = up_f32 + r * 1536;
                __m512 ss1 = _mm512_setzero_ps();
                for (uint32_t k = 0; k < D; k += 16) { __m512 v = _mm512_load_ps(su + k); ss1 = _mm512_fmadd_ps(v, v, ss1); }
                const __m512 vr1 = _mm512_set1_ps(1.0f / std::sqrt(_mm512_reduce_add_ps(ss1) * inv_D + 1e-6f));
                __m512 ss2 = _mm512_setzero_ps();
                for (uint32_t k = 0; k < D; k += 16) {
                    __m512 nx = _mm512_mul_ps(_mm512_mul_ps(_mm512_load_ps(su + k), vr1), load_bf16_16(wn + k));
                    __m512 nr = _mm512_mul_ps(_mm512_add_ps(load_bf16_16(sr[r] + k), nx), vsc);
                    store_bf16_16(sr[r] + k, nr);
                    __m512 nrb = load_bf16_16(sr[r] + k);
                    ss2 = _mm512_fmadd_ps(nrb, nrb, ss2);
                }
                vr2[r] = _mm512_set1_ps(1.0f / std::sqrt(_mm512_reduce_add_ps(ss2) * inv_D + 1e-6f));
            }
            if (full) {
                uint8_t* d = gdst;
                for (uint32_t kt = 0; kt < kt_n; kt += 2, d += 2 * TILE_BYTES) {
                    const uint32_t k = kt * 8;
                    const __m512 vw = load_bf16_16(wi + k);
                    for (int r = 0; r < 8; r++)
                        pack16_f32(_mm512_mul_ps(_mm512_mul_ps(load_bf16_16(sr[r] + k), vr2[r]), vw),
                                   d + r * 9, d + TILE_BYTES + r * 9);
                }
            } else {
                std::memset(gdst, 0, grp_bytes);
                for (int r = 0; r < 8; r++) {
                    const int row = base_r + r;
                    if (row < r0 || row >= r0 + n) continue;
                    uint8_t* d = gdst + (size_t)r * 9;
                    for (uint32_t kt = 0; kt < kt_n; kt += 2, d += 2 * TILE_BYTES) {
                        const uint32_t k = kt * 8;
                        pack16_f32(_mm512_mul_ps(_mm512_mul_ps(load_bf16_16(sr[r] + k), vr2[r]), load_bf16_16(wi + k)),
                                   d, d + TILE_BYTES);
                    }
                }
            }
        }
    });
}

/// Complete acc16 + switches prefill runner for Gemma4E (15 non-skip layers on E2B).
class gemma4e_acc16_runner {
public:
    bool ready = false;
    gemma4e_desc* desc = nullptr;
    npu_xclbin_manager* npu = nullptr;
    npu_app_manager* mgr = nullptr;
    gemma4e_launch sw;
    uint32_t MAX_L = 0;

    // Apps in the single switches hw_context (slot 0 = SWA, slot 1 = Global because proj_weights offsets differ!)
    npu_app app_qkv[2], app_o[2], app_glu[2], app_down[2];
    npu_app app_kv_last; // Layer (non_skip_layers - 1) KV-only projection (1536 -> 1024 on E2B)
    // 2-half pipelined apps ([slot][half]) for rows >= 1024
    npu_app app_qkv_h[2][2], app_o_h[2][2], app_glu_h[2][2], app_down_h[2][2];
    npu_app app_kv_last_h[2];
    npu_app app_pli_gate_h[2], app_pli_up_h[2];
    npu_app app_swa, app_attn;
    npu_app app_pli_down, app_pli_gate, app_pli_up;
    bool kv_last_supported = false;

    // Pre-packed TEXT_W16 PLI weights (non-skip layers only!) + CPU AVX512_BF16 PLI weights
    buffer<uint8_t> w16_pli_down;
    std::vector<buffer<uint8_t>> w16_pli_gate;
    std::vector<buffer<uint8_t>> w16_pli_up;
    std::vector<std::vector<uint16_t>> cpu_pli_gate_dp;
    std::vector<std::vector<uint16_t>> cpu_pli_up_dp;
    bool use_cpu_pli = false;
    uint32_t pli_down_pad = 0; // 15 * 256 = 3840 -> 4096
    uint32_t pli_gate_pad = 1024;

    // Cached per-layer XRT runs & runlists (bounded to rows <= 2048 && L_begin == 0 to prevent ENOSPC on 32K)
#if !defined(FLM_USE_HRX)
    struct CachedLayerRuns {
        xrt::run qkv[3], o[2];
        xrt::runlist attn_rl;
        xrt::runlist mlp_rl[2];
        xrt::runlist pg_h0_rl, pu_h1_rl;
        xrt::run pg_h1, pu_h0;
    };
    struct CachedPass {
        int rows = -1, l_end = -1;
        xrt::runlist pli_pre_rl;
        std::vector<CachedLayerRuns> layers;
    } cache;
#endif

    // Grow-only reusable BOs & per-call RoPE cos/sin cache
    // Separate per-half BOs (*_h[2]) ensure CPU sync/write on one half NEVER shares an XRT BO with an active NPU DMA on the other half!
    buffer<uint8_t> x_hidden, x_attn, x_hid, x_pli;
    buffer<uint8_t> x_hidden_h[2], x_attn_h[2];
    buffer<bf16> qkv_buf, y_buf, pli_down_y, pli_gate_y;
    buffer<bf16> qkv_buf_h[2], y_buf_h[2];
    std::vector<float> cos_swa, sin_swa, cos_glob, sin_glob;
    int cap_rows = 0;
    int seq_rows = -1;
    int seq_l_begin = -1, seq_l_end = -1;

    gemma4e_acc16_runner(gemma4e_desc* desc, npu_xclbin_manager* npu, const std::string& xclbin_dir, uint32_t MAX_L)
        : desc(desc), npu(npu), MAX_L(MAX_L)
    {
#if !defined(FLM_USE_HRX)
        const char* no_acc = std::getenv("FLM_GEMMA4E_NO_ACC16");
        if (no_acc && no_acc[0] && no_acc[0] != '0') return;
        const char* no_sw = std::getenv("FLM_GEMMA4E_NO_SWITCH");
        if (no_sw && no_sw[0] && no_sw[0] != '0') return;

        // Only enable when D and QKV shapes fit SHARE_Q4_1 (e.g. E2B: D=1536, SWA_QKV=2560, GLOB_QKV=5120, I=6144)
        const uint32_t swa_qkv  = desc->SWA_DQ + desc->SWA_DK + desc->SWA_DV;
        const uint32_t glob_qkv = desc->DQ + desc->DK + desc->DV;
        if (desc->D % 512 != 0 || desc->D < 1536 || desc->INTERMEDIATE_SIZE % 1024 != 0 ||
            swa_qkv % 512 != 0 || swa_qkv < 1536 || glob_qkv % 512 != 0 || glob_qkv < 1536) return;

        std::string base_xclbin = utils::path_join(xclbin_dir, "mm_acc16_q41.xclbin");
        if (!std::filesystem::exists(base_xclbin))
            base_xclbin = utils::path_join(xclbin_dir, "gemma4e_prefill_switches_base.xclbin");
        const std::string sw_file = utils::path_join(xclbin_dir, "gemma4e_prefill.switches");
        if (!std::filesystem::exists(base_xclbin) || !std::filesystem::exists(sw_file)) return;

        mgr = npu->register_xclbin(base_xclbin);
        sw.ensure(mgr, sw_file);
        if (!sw.ready) return;

        for (int s = 0; s < 2; s++) {
            app_qkv[s]  = mgr->create_app();
            app_o[s]    = mgr->create_app();
            app_glu[s]  = mgr->create_app();
            app_down[s] = mgr->create_app();
            for (int h = 0; h < 2; h++) {
                app_qkv_h[s][h]  = mgr->create_app();
                app_o_h[s][h]    = mgr->create_app();
                app_glu_h[s][h]  = mgr->create_app();
                app_down_h[s][h] = mgr->create_app();
            }
        }
        app_kv_last = mgr->create_app();
        for (int h = 0; h < 2; h++) {
            app_kv_last_h[h]  = mgr->create_app();
            app_pli_gate_h[h] = mgr->create_app();
            app_pli_up_h[h]   = mgr->create_app();
        }
        app_swa      = mgr->create_app();
        app_attn     = mgr->create_app();
        app_pli_down = mgr->create_app();
        app_pli_gate = mgr->create_app();
        app_pli_up   = mgr->create_app();
        {
            const gemma4e_layer_type_t last_t = desc->layer_types[desc->non_skip_layers - 1];
            const uint32_t last_kv = desc->get_DK(last_t) + desc->get_DV(last_t);
            kv_last_supported = (last_kv % ROUND_N == 0);
        }

        const uint32_t raw_down = (uint32_t)(desc->non_skip_layers - 1) * desc->PLI_D; // layer n_ns-1 skips full-batch PLI!
        pli_down_pad = ((raw_down + 511) / 512) * 512;
        if (pli_down_pad < 1536) pli_down_pad = ((raw_down + ROUND_N - 1) / ROUND_N) * ROUND_N;
        const char* npu_pli_env = std::getenv("FLM_GEMMA4E_NPU_PLI");
        const bool force_npu_pli = (npu_pli_env && npu_pli_env[0] && npu_pli_env[0] != '0');
        use_cpu_pli = !force_npu_pli && cpu_has_avx512_bf16() && (desc->D == 1536) && (desc->PLI_D == 256);
        ready = true;
#else
        (void)xclbin_dir;
#endif
    }

    /// Pre-pack BF16 PLI weights into TEXT_W16 BOs once after load_weights().
    void pack_pli_weights(const buffer<bf16>& pli_down_weights, const std::vector<buffer<bf16>>& pli_gate_up_weights) {
        if (!ready) return;
        const uint32_t D = desc->D, P = desc->PLI_D, n_ns = desc->non_skip_layers;
        w16_pli_down = mgr->create_bo_buffer<uint8_t>(w16_bytes(D, pli_down_pad));
        pack_w16_from_prefill_blocked(w16_pli_down.data(), pli_down_weights.data(), D, (n_ns - 1) * P, pli_down_pad);
        w16_pli_down.sync_to_device();

        w16_pli_gate.resize(n_ns);
        w16_pli_up.resize(n_ns);
        if (use_cpu_pli) {
            cpu_pli_gate_dp.resize(n_ns);
            cpu_pli_up_dp.resize(n_ns);
        }
        for (uint32_t l = 0; l < n_ns; l++) {
            w16_pli_gate[l] = mgr->create_bo_buffer<uint8_t>(w16_bytes(D, pli_gate_pad));
            pack_w16_from_prefill_blocked(w16_pli_gate[l].data(), pli_gate_up_weights[l].data(), D, P, pli_gate_pad);
            w16_pli_gate[l].sync_to_device();

            w16_pli_up[l] = mgr->create_bo_buffer<uint8_t>(w16_bytes(P, D));
            pack_w16_from_prefill_blocked(w16_pli_up[l].data(), pli_gate_up_weights[l].data() + (size_t)P * D, P, D, D);
            w16_pli_up[l].sync_to_device();

            if (use_cpu_pli) {
                cpu_pli_gate_dp[l].resize((size_t)D * P);
                pack_bf16_dp_from_prefill_blocked(cpu_pli_gate_dp[l].data(), pli_gate_up_weights[l].data(), D, P);
                cpu_pli_up_dp[l].resize((size_t)P * D);
                pack_bf16_dp_from_prefill_blocked(cpu_pli_up_dp[l].data(), pli_gate_up_weights[l].data() + (size_t)P * D, P, D);
            }
        }
    }

    void setup(int rows, int L_begin_chunked, int L_end_chunked) {
        if (!ready) return;
        const uint32_t D = desc->D, I = desc->INTERMEDIATE_SIZE, P = desc->PLI_D;
        const uint32_t max_dq  = std::max(desc->DQ, desc->SWA_DQ);
        const uint32_t max_qkv = std::max(desc->DQ + desc->DK + desc->DV, desc->SWA_DQ + desc->SWA_DK + desc->SWA_DV);
        if (rows > cap_rows) {
            x_hidden   = mgr->create_bo_buffer<uint8_t>(x_bytes(rows, D));
            x_attn     = mgr->create_bo_buffer<uint8_t>(x_bytes(rows, max_dq));
            x_hid      = mgr->create_bo_buffer<uint8_t>(hid_bytes_compact(rows, I));
            x_pli      = mgr->create_bo_buffer<uint8_t>(x_bytes(rows, P));
            qkv_buf    = mgr->create_bo_buffer<bf16>((size_t)rows * max_qkv);
            y_buf      = mgr->create_bo_buffer<bf16>((size_t)rows * D);
            pli_down_y = mgr->create_bo_buffer<bf16>((size_t)rows * pli_down_pad);
            pli_gate_y = mgr->create_bo_buffer<bf16>((size_t)rows * pli_gate_pad);
            const int hcap = std::max(512, rows / 2);
            for (int h = 0; h < 2; h++) {
                x_hidden_h[h] = mgr->create_bo_buffer<uint8_t>(x_bytes(hcap, D));
                x_attn_h[h]   = mgr->create_bo_buffer<uint8_t>(x_bytes(hcap, max_dq));
                qkv_buf_h[h]  = mgr->create_bo_buffer<bf16>((size_t)hcap * max_qkv);
                y_buf_h[h]    = mgr->create_bo_buffer<bf16>((size_t)hcap * D);
            }
            cap_rows = rows;
#if !defined(FLM_USE_HRX)
            cache.rows = -1;
#endif
        }
        if (rows != seq_rows) {
            for (int slot = 0; slot < 2; slot++) {
                const gemma4e_layer_type_t type = slot ? e_gemma4e_global_layer : e_gemma4e_swa_layer;
                const gemma4e_layer_weight_def& W = desc->weight_desc(type);
                const uint32_t dq  = desc->get_DQ(type);
                const uint32_t qkv = dq + desc->get_DK(type) + desc->get_DV(type);
                gen_q41_seq(app_qkv[slot].seq(),  rows, D,  qkv,   W.attn_q.offset,      0, 0);
                gen_q41_seq(app_o[slot].seq(),    rows, dq, D,     W.attn_output.offset, 0, 0);
                gen_q41_seq(app_glu[slot].seq(),  rows, D,  2 * I, W.ffn_up_gate.offset, 0, 7);
                gen_q41_seq(app_down[slot].seq(), rows, I,  D,     W.ffn_down.offset,    0, 0, 0, 0, /*x_hid=*/true);
            }
            if (kv_last_supported) {
                const gemma4e_layer_type_t last_t = desc->layer_types[desc->non_skip_layers - 1];
                const gemma4e_layer_weight_def& Wl = desc->weight_desc(last_t);
                const uint32_t kv = desc->get_DK(last_t) + desc->get_DV(last_t);
                gen_q41_seq(app_kv_last.seq(), rows, D, kv, Wl.attn_k.offset, 0, 0);
            }
            gen_w16_seq(app_pli_down.seq(), rows, D, pli_down_pad, 0, 0, 0);
            gen_w16_seq(app_pli_gate.seq(), rows, D, pli_gate_pad, 0, 0, 2); // act=2 GELU
            gen_w16_seq(app_pli_up.seq(),   rows, P, D,            0, 0, 0);

            if (rows >= 1024 && ((rows / ROUND_M) % 2 == 0)) {
                const uint32_t hr = (uint32_t)(rows / 2);
                for (int slot = 0; slot < 2; slot++) {
                    const gemma4e_layer_type_t type = slot ? e_gemma4e_global_layer : e_gemma4e_swa_layer;
                    const gemma4e_layer_weight_def& W = desc->weight_desc(type);
                    const uint32_t dq  = desc->get_DQ(type);
                    const uint32_t qkv = dq + desc->get_DK(type) + desc->get_DV(type);
                    for (int h = 0; h < 2; h++) {
                        // Separate per-half BOs -> offset 0 inside each half BO!
                        gen_q41_seq(app_qkv_h[slot][h].seq(),  hr, D,  qkv,   W.attn_q.offset,      0, 0, 0);
                        gen_q41_seq(app_o_h[slot][h].seq(),    hr, dq, D,     W.attn_output.offset, 0, 0, 0);
                        gen_q41_seq(app_glu_h[slot][h].seq(),  hr, D,  2 * I, W.ffn_up_gate.offset, 0, 7, 0);
                        gen_q41_seq(app_down_h[slot][h].seq(), hr, I,  D,     W.ffn_down.offset,    0, 0, 0, 0, /*x_hid=*/true);
                    }
                }
                if (kv_last_supported) {
                    const gemma4e_layer_type_t last_t = desc->layer_types[desc->non_skip_layers - 1];
                    const gemma4e_layer_weight_def& Wl = desc->weight_desc(last_t);
                    const uint32_t kv = desc->get_DK(last_t) + desc->get_DV(last_t);
                    for (int h = 0; h < 2; h++)
                        gen_q41_seq(app_kv_last_h[h].seq(), hr, D, kv, Wl.attn_k.offset, 0, 0, 0);
                }
                for (int h = 0; h < 2; h++) {
                    gen_w16_seq(app_pli_gate_h[h].seq(), hr, D, pli_gate_pad, 0, (size_t)h * hr * pli_gate_pad, 2, 0);
                    gen_w16_seq(app_pli_up_h[h].seq(),   hr, P, D,            0, 0, 0, h ? x_bytes(hr, P) : 0);
                }
            }
            seq_rows = rows;
#if !defined(FLM_USE_HRX)
            cache.rows = -1;
#endif
        }
        if (L_begin_chunked != seq_l_begin || L_end_chunked != seq_l_end) {
            gen_swa_kv4_seq(app_swa.seq(),  desc, MAX_L, L_begin_chunked, L_end_chunked);
            gen_mha_kv2_seq(app_attn.seq(), desc, MAX_L, L_begin_chunked, L_end_chunked);
            seq_l_begin = L_begin_chunked;
            seq_l_end   = L_end_chunked;
#if !defined(FLM_USE_HRX)
            cache.rows = -1;
#endif
        }
    }

#if !defined(FLM_USE_HRX)
    /// Run the entire non-skip prefill pass (PLI pre-pass + all 15 non-skip layers) inside ONE hw_context.
    void run_non_skip_pass(
        const gemma4e_prefill_shape& s,
        buffer<bf16>& residual_buffer,
        buffer<bf16>& pli_embed_buffer,
        buffer<bf16>& q_buffer,
        buffer<bf16>& attn_out_buffer,
        buffer<bf16>& kv_cache_sliding_prefill,
        buffer<bf16>& kv_cache_global_prefill,
        std::vector<buffer<u8>>& proj_weights,
        std::vector<buffer<bf16>>& rms_weights,
        std::vector<buffer<bf16>>& rope_rms_weights,
        std::vector<buffer<bf16>>& kv_caches,
        const buffer<float>& layer_scale,
        const std::vector<gemma4e_layer_type_t>& layer_types,
        size_t& global_scratch_rows,
        size_t& sliding_scratch_rows)
    {
        const uint32_t D = desc->D, P = desc->PLI_D;
        const uint32_t n_ns = desc->non_skip_layers;
        const int rows = s.L_padded_512;

        gemma4e_array_lock lock(sw.ready);
        PROF_GROUP("acc16");
        PROF_BEGIN();

        // Precompute RoPE cos/sin tables once for this prefill call (shared across all 12 SWA / 3 Global layers)
        const int swa_half  = desc->SWA_DH / 2;
        const int glob_half = desc->DH / 2;
        cos_swa.resize((size_t)s.L_effective * swa_half);
        sin_swa.resize((size_t)s.L_effective * swa_half);
        cos_glob.resize((size_t)s.L_effective * glob_half);
        sin_glob.resize((size_t)s.L_effective * glob_half);
        prefill_pool().run(s.L_effective, [&](int64_t a, int64_t b) {
            for (int64_t idx = a; idx < b; idx++) {
                const float pos = (float)(s.L_begin + (int)idx);
                float* cs_s = cos_swa.data()  + (size_t)idx * swa_half;
                float* sn_s = sin_swa.data()  + (size_t)idx * swa_half;
                for (int j = 0; j < swa_half; j++) {
                    const float ang = gemma4e_cpu_func::inv_freq_swa[j] * pos;
                    cs_s[j] = std::cos(ang); sn_s[j] = std::sin(ang);
                }
                float* cs_g = cos_glob.data() + (size_t)idx * glob_half;
                float* sn_g = sin_glob.data() + (size_t)idx * glob_half;
                for (int j = 0; j < glob_half; j++) {
                    const float ang = gemma4e_cpu_func::inv_freq_global[j] * pos;
                    cs_g[j] = std::cos(ang); sn_g[j] = std::sin(ang);
                }
            }
        });
        PROF_TICK("rope_tbl");

        // 0. PLI pre-pass (14 non-skip layers only!) on w16 — cached when rows <= 2048 && L_begin == 0!
        pack_x_bf16(x_hidden.data(), residual_buffer.data(), rows, s.L_offset, s.L_effective, D);
        x_hidden.sync_range_to_device_exact(0, x_bytes(rows, D));
        PROF_TICK("pli_pre.pack");
        const bool can_cache_pre = (rows <= 2048 && s.L_begin_chunked == 0);
        if (can_cache_pre && cache.rows == rows && cache.l_end == s.L_end_chunked && cache.pli_pre_rl) {
            cache.pli_pre_rl.execute();
            cache.pli_pre_rl.wait();
        } else {
            xrt::runlist rl = mgr->create_runlist();
            rl.add(sw.make_run("cold_mm"));
            rl.add(sw.make_run("mm_then_w16"));
            rl.add(app_pli_down.create_run(pli_down_y, x_hidden, w16_pli_down));
            rl.add(sw.make_run("w16_then_mm"));
            rl.execute();
            rl.wait();
            if (can_cache_pre) cache.pli_pre_rl = std::move(rl);
        }
        pli_down_y.sync_range_from_device_exact((size_t)s.L_offset * pli_down_pad * sizeof(bf16),
                                                (size_t)s.L_effective * pli_down_pad * sizeof(bf16));
        PROF_TICK("pli_pre.npu");
        const bf16* pli_in_norm = rope_rms_weights[0].data() + desc->get_pli_norm_offset(layer_types[0]);

        // Helper to sync valid rows in [row_a, row_b) of a bf16 buffer with stride `pitch`
        auto sync_bf16_half = [&](buffer<bf16>& buf, int row_a, int row_b, uint32_t pitch, bool to_dev) {
            const int va = std::max(row_a, s.L_offset);
            const int vb = std::min(row_b, s.L_offset + s.L_effective);
            if (vb <= va) return;
            const size_t off = (size_t)va * pitch * sizeof(bf16);
            const size_t len = (size_t)(vb - va) * pitch * sizeof(bf16);
            if (to_dev) buf.sync_range_to_device_exact(off, len);
            else        buf.sync_range_from_device_exact(off, len);
        };

        const bool use_2half = (rows >= 1024 && ((rows / ROUND_M) % 2 == 0));
        if (use_2half) {
            const int hr = rows / 2;
            const int idx_mid = std::clamp(hr - s.L_offset, 0, s.L_effective);
            // Local valid range [lr0[h], lr0[h] + ln[h]) inside each separate hr-row half BO
            const int lr0[2] = { std::clamp(s.L_offset, 0, hr), std::clamp(s.L_offset - hr, 0, hr) };
            const int ln[2]  = {
                std::max(0, std::min(hr, s.L_offset + s.L_effective) - lr0[0]),
                std::max(0, std::min(hr, s.L_offset + s.L_effective - hr) - lr0[1])
            };
            auto sync_hbo = [&](buffer<bf16>& hbuf, int h, uint32_t pitch, bool to_dev) {
                if (ln[h] <= 0) return;
                const size_t off = (size_t)lr0[h] * pitch * sizeof(bf16);
                const size_t len = (size_t)ln[h] * pitch * sizeof(bf16);
                if (to_dev) hbuf.sync_range_to_device_exact(off, len);
                else        hbuf.sync_range_from_device_exact(off, len);
            };

            const bool can_cache = (rows <= 2048 && s.L_begin_chunked == 0);
            if (can_cache && (cache.rows != rows || cache.l_end != s.L_end_chunked)) {
                cache.layers.clear();
                cache.layers.resize(n_ns);
                for (uint32_t l = 0; l < n_ns; l++) {
                    const bool is_glob = is_global_layer(layer_types[l]);
                    const int slot = is_glob ? 1 : 0;
                    const bool last_kv = (l == n_ns - 1) && kv_last_supported;
                    auto& C = cache.layers[l];
                    for (int h = 0; h < 2; h++) {
                        C.qkv[h] = last_kv
                            ? app_kv_last_h[h].create_run(qkv_buf_h[h], x_hidden_h[h], proj_weights[l])
                            : app_qkv_h[slot][h].create_run(qkv_buf_h[h], x_hidden_h[h], proj_weights[l]);
                    }
                    if (l < n_ns - 1) {
                        buffer<bf16>& kv_pre = is_glob ? kv_cache_global_prefill : kv_cache_sliding_prefill;
                        C.attn_rl = mgr->create_runlist();
                        if (is_glob) {
                            C.attn_rl.add(sw.make_run("mm_then_attn"));
                            C.attn_rl.add(app_attn.create_run(attn_out_buffer, q_buffer, kv_pre));
                            C.attn_rl.add(sw.make_run("attn_then_mm"));
                        } else {
                            C.attn_rl.add(sw.make_run("mm_then_swa"));
                            C.attn_rl.add(app_swa.create_run(attn_out_buffer, q_buffer, kv_pre));
                            C.attn_rl.add(sw.make_run("swa_then_mm"));
                        }
                        for (int h = 0; h < 2; h++) {
                            C.o[h] = app_o_h[slot][h].create_run(y_buf_h[h], x_attn_h[h], proj_weights[l]);
                            C.mlp_rl[h] = mgr->create_runlist();
                            C.mlp_rl[h].add(sw.make_run("mm_then_mm_glu"));
                            C.mlp_rl[h].add(app_glu_h[slot][h].create_run(x_hid, x_hidden_h[h], proj_weights[l]));
                            C.mlp_rl[h].add(sw.make_run("mm_glu_then_mm"));
                            C.mlp_rl[h].add(app_down_h[slot][h].create_run(y_buf_h[h], x_hid, proj_weights[l]));
                        }
                        if (!use_cpu_pli) {
                            C.pg_h0_rl = mgr->create_runlist();
                            C.pg_h0_rl.add(sw.make_run("mm_then_w16"));
                            C.pg_h0_rl.add(app_pli_gate_h[0].create_run(pli_gate_y, x_hidden_h[0], w16_pli_gate[l]));
                            C.pg_h1 = app_pli_gate_h[1].create_run(pli_gate_y, x_hidden_h[1], w16_pli_gate[l]);
                            C.pu_h0 = app_pli_up_h[0].create_run(y_buf_h[0], x_pli, w16_pli_up[l]);
                            C.pu_h1_rl = mgr->create_runlist();
                            C.pu_h1_rl.add(app_pli_up_h[1].create_run(y_buf_h[1], x_pli, w16_pli_up[l]));
                            C.pu_h1_rl.add(sw.make_run("w16_then_mm"));
                        }
                    }
                }
                cache.rows  = rows;
                cache.l_end = s.L_end_chunked;
            }

            // Pack Layer 0 QKV h0 -> x_hidden_h[0], launch h0 async, run pli_pre_post + pack h1 -> x_hidden_h[1]!
            rms_norm_and_pack_x_range(x_hidden_h[0].data(), residual_buffer.data(), rms_weights[0].data(),
                                      0, hr, lr0[0], ln[0], D);
            x_hidden_h[0].sync_range_to_device_exact(0, x_bytes(hr, D));
            PROF_TICK("qkv.pack");

            const int slot0 = is_global_layer(layer_types[0]) ? 1 : 0;
            xrt::run qkv_h0_dyn;
            xrt::run* qkv_h0_ptr = can_cache ? &cache.layers[0].qkv[0]
                : &(qkv_h0_dyn = app_qkv_h[slot0][0].create_run(qkv_buf_h[0], x_hidden_h[0], proj_weights[0]));
            qkv_h0_ptr->start();

            pli_pre_post(pli_embed_buffer.data(), pli_down_y.data(), pli_down_pad, pli_in_norm,
                         s.L_offset, s.L_effective, n_ns - 1, desc->num_hidden_layers, P, D);
            rms_norm_and_pack_x_range(x_hidden_h[1].data(), residual_buffer.data() + (size_t)hr * D, rms_weights[0].data(),
                                      0, hr, lr0[1], ln[1], D);
            x_hidden_h[1].sync_range_to_device_exact(0, x_bytes(hr, D));
            PROF_TICK("pli_pre.cpu");

            for (uint32_t l = 0; l < n_ns; l++) {
                const gemma4e_layer_type_t type = layer_types[l];
                const bool is_glob = is_global_layer(type);
                const int slot = is_glob ? 1 : 0;
                const int DH = desc->get_DH(type);
                const int DQ = desc->get_DQ(type);
                const int DK = desc->get_DK(type);
                const int DV = desc->get_DV(type);
                const bool last_kv_only = (l == n_ns - 1) && kv_last_supported;
                const uint32_t qkv_dim = last_kv_only ? (uint32_t)(DK + DV) : (uint32_t)(DQ + DK + DV);

                const bf16* w_pa   = rms_weights[l].data() + D;
                const bf16* w_pf   = rms_weights[l].data() + 2 * D;
                const bf16* w_pff  = rms_weights[l].data() + 3 * D;
                const bf16* w_pli  = rope_rms_weights[l].data() + desc->get_post_pli_norm_offset(type);
                const bf16* q_norm = rope_rms_weights[l].data() + desc->get_q_norm_offset(type);
                const bf16* k_norm = rope_rms_weights[l].data() + desc->get_k_norm_offset(type);

                buffer<bf16>& kv_pre = is_glob ? kv_cache_global_prefill : kv_cache_sliding_prefill;
                buffer<bf16>& kv_dec = kv_caches[l];

                qkv_h0_ptr->wait();
                xrt::run qkv_h1_dyn;
                xrt::run* qkv_h1_ptr = nullptr;
                if (can_cache) { qkv_h1_ptr = &cache.layers[l].qkv[1]; }
                else {
                    qkv_h1_dyn = last_kv_only
                        ? app_kv_last_h[1].create_run(qkv_buf_h[1], x_hidden_h[1], proj_weights[l])
                        : app_qkv_h[slot][1].create_run(qkv_buf_h[1], x_hidden_h[1], proj_weights[l]);
                    qkv_h1_ptr = &qkv_h1_dyn;
                }
                qkv_h1_ptr->start();
                PROF_TICK("qkv.npu");

                if (l < n_ns - 1) {
                    if (is_glob) {
                        if (s.L_begin > 0) {
                            const size_t v_base = (size_t)MAX_L * DK * sizeof(bf16);
                            kv_dec.sync_range_from_device_exact(0, (size_t)s.L_begin * DK * sizeof(bf16));
                            kv_dec.sync_range_from_device_exact(v_base, (size_t)s.L_begin * DV * sizeof(bf16));
                            std::memcpy(kv_pre.data(), kv_dec.data(), (size_t)s.L_begin * DK * sizeof(bf16));
                            std::memcpy(kv_pre.data() + (size_t)MAX_L * DK, kv_dec.data() + (size_t)MAX_L * DK, (size_t)s.L_begin * DV * sizeof(bf16));
                        }
                    } else {
                        const int S = desc->SLIDING_LENGTH;
                        const int in_mem = std::max(0, s.L_begin - S);
                        const int part1 = in_mem - s.sliding_l_begin;
                        const int part2 = s.L_begin - in_mem;
                        if (part1 > 0) {
                            std::memset(kv_pre.data() + (size_t)s.sliding_l_begin * DK, 0, (size_t)part1 * DK * sizeof(bf16));
                            std::memset(kv_pre.data() + (size_t)MAX_L * DK + (size_t)s.sliding_l_begin * DV, 0, (size_t)part1 * DV * sizeof(bf16));
                        }
                        if (part2 > 0) {
                            kv_dec.sync_from_device();
                            for (int i = 0; i < part2; i++) {
                                const int ring = (in_mem + i) % S;
                                std::memcpy(kv_pre.data() + (size_t)(in_mem + i) * DK, kv_dec.data() + (size_t)ring * DK, (size_t)DK * sizeof(bf16));
                                std::memcpy(kv_pre.data() + (size_t)MAX_L * DK + (size_t)(in_mem + i) * DV, kv_dec.data() + (size_t)S * DK + (size_t)ring * DV, (size_t)DV * sizeof(bf16));
                            }
                        }
                    }
                }
                sync_hbo(qkv_buf_h[0], 0, qkv_dim, false);
                process_qkv_and_scatter_range(qkv_buf_h[0].data(), qkv_dim, q_buffer.data(), kv_pre.data(), kv_dec.data(),
                                              MAX_L, desc->SLIDING_LENGTH, is_glob, q_norm, k_norm,
                                              is_glob ? cos_glob.data() : cos_swa.data(),
                                              is_glob ? sin_glob.data() : sin_swa.data(),
                                              DH, DQ, DK, DV, s.L_offset, s.L_begin, s.L_effective, 0, idx_mid, last_kv_only, 0);

                qkv_h1_ptr->wait();
                sync_hbo(qkv_buf_h[1], 1, qkv_dim, false);
                process_qkv_and_scatter_range(qkv_buf_h[1].data(), qkv_dim, q_buffer.data(), kv_pre.data(), kv_dec.data(),
                                              MAX_L, desc->SLIDING_LENGTH, is_glob, q_norm, k_norm,
                                              is_glob ? cos_glob.data() : cos_swa.data(),
                                              is_glob ? sin_glob.data() : sin_swa.data(),
                                              DH, DQ, DK, DV, s.L_offset, s.L_begin, s.L_effective, idx_mid, s.L_effective, last_kv_only, hr);

                if (l == n_ns - 1) {
                    if (is_glob) {
                        const size_t v_base = (size_t)MAX_L * DK * sizeof(bf16);
                        kv_dec.sync_range_to_device_exact((size_t)s.L_begin * DK * sizeof(bf16), (size_t)s.L_effective * DK * sizeof(bf16));
                        kv_dec.sync_range_to_device_exact(v_base + (size_t)s.L_begin * DV * sizeof(bf16), (size_t)s.L_effective * DV * sizeof(bf16));
                    } else {
                        kv_dec.sync_to_device();
                    }
                    PROF_TICK("qkv.rope_sync");
                    break;
                }

                q_buffer.sync_range_to_device_exact((size_t)s.L_offset * DQ * sizeof(bf16),
                                                    (size_t)s.L_effective * DQ * sizeof(bf16));
                if (is_glob) {
                    const size_t v_base = (size_t)MAX_L * DK * sizeof(bf16);
                    kv_pre.sync_range_to_device_exact(0, (size_t)(s.L_begin + s.L_effective) * DK * sizeof(bf16));
                    kv_pre.sync_range_to_device_exact(v_base, (size_t)(s.L_begin + s.L_effective) * DV * sizeof(bf16));
                    global_scratch_rows = std::max(global_scratch_rows, (size_t)(s.L_begin + s.L_effective));
                } else {
                    const size_t sr = (size_t)(s.L_end_chunked - s.sliding_l_begin);
                    kv_pre.sync_range_to_device_exact((size_t)s.sliding_l_begin * DK * sizeof(bf16), sr * DK * sizeof(bf16));
                    kv_pre.sync_range_to_device_exact((size_t)MAX_L * DK * sizeof(bf16) + (size_t)s.sliding_l_begin * DV * sizeof(bf16), sr * DV * sizeof(bf16));
                    sliding_scratch_rows = std::max(sliding_scratch_rows, (size_t)(s.L_begin + s.L_effective));
                }
                PROF_TICK("qkv.rope_sync");

                // 3. Attention (overlap kv_dec sync — separate BO!)
                {
                    xrt::runlist rl_dyn;
                    xrt::runlist* rl_ptr = nullptr;
                    if (can_cache) { rl_ptr = &cache.layers[l].attn_rl; }
                    else {
                        rl_dyn = mgr->create_runlist();
                        if (is_glob) {
                            rl_dyn.add(sw.make_run("mm_then_attn"));
                            rl_dyn.add(app_attn.create_run(attn_out_buffer, q_buffer, kv_pre));
                            rl_dyn.add(sw.make_run("attn_then_mm"));
                        } else {
                            rl_dyn.add(sw.make_run("mm_then_swa"));
                            rl_dyn.add(app_swa.create_run(attn_out_buffer, q_buffer, kv_pre));
                            rl_dyn.add(sw.make_run("swa_then_mm"));
                        }
                        rl_ptr = &rl_dyn;
                    }
                    rl_ptr->execute();
                    if (is_glob) {
                        const size_t v_base = (size_t)MAX_L * DK * sizeof(bf16);
                        kv_dec.sync_range_to_device_exact((size_t)s.L_begin * DK * sizeof(bf16), (size_t)s.L_effective * DK * sizeof(bf16));
                        kv_dec.sync_range_to_device_exact(v_base + (size_t)s.L_begin * DV * sizeof(bf16), (size_t)s.L_effective * DV * sizeof(bf16));
                    } else {
                        kv_dec.sync_to_device();
                    }
                    rl_ptr->wait();
                }
                PROF_TICK(is_glob ? "attn.global" : "attn.swa");

                // 4. O proj 2-half pipeline
                sync_bf16_half(attn_out_buffer, 0, hr, DQ, false);
                pack_x_bf16_range(x_attn_h[0].data(), attn_out_buffer.data(), 0, hr, lr0[0], ln[0], DQ);
                x_attn_h[0].sync_range_to_device_exact(0, x_bytes(hr, DQ));
                PROF_TICK("o.pack");

                xrt::run o_h0_dyn, o_h1_dyn;
                xrt::run* o_h0_ptr = can_cache ? &cache.layers[l].o[0] : &(o_h0_dyn = app_o_h[slot][0].create_run(y_buf_h[0], x_attn_h[0], proj_weights[l]));
                o_h0_ptr->start();
                sync_bf16_half(attn_out_buffer, hr, rows, DQ, false);
                pack_x_bf16_range(x_attn_h[1].data(), attn_out_buffer.data() + (size_t)hr * DQ, 0, hr, lr0[1], ln[1], DQ);
                x_attn_h[1].sync_range_to_device_exact(0, x_bytes(hr, DQ));
                o_h0_ptr->wait();

                xrt::run* o_h1_ptr = can_cache ? &cache.layers[l].o[1] : &(o_h1_dyn = app_o_h[slot][1].create_run(y_buf_h[1], x_attn_h[1], proj_weights[l]));
                o_h1_ptr->start();
                sync_hbo(y_buf_h[0], 0, D, false);
                post_norm_resid_and_pack_next_range(residual_buffer.data(), y_buf_h[0].data(), w_pa,
                                                    x_hidden_h[0].data(), w_pf, 0, hr, lr0[0], ln[0], D);
                x_hidden_h[0].sync_range_to_device_exact(0, x_bytes(hr, D));
                o_h1_ptr->wait();
                PROF_TICK("o.npu");

                // 5. MLP 2-half pipeline (disjoint BOs: x_hidden_h[0/1], y_buf_h[0/1]!)
                xrt::runlist mlp_h0_dyn, mlp_h1_dyn;
                xrt::runlist* mlp_h0_ptr = nullptr;
                if (can_cache) { mlp_h0_ptr = &cache.layers[l].mlp_rl[0]; }
                else {
                    mlp_h0_dyn = mgr->create_runlist();
                    mlp_h0_dyn.add(sw.make_run("mm_then_mm_glu"));
                    mlp_h0_dyn.add(app_glu_h[slot][0].create_run(x_hid, x_hidden_h[0], proj_weights[l]));
                    mlp_h0_dyn.add(sw.make_run("mm_glu_then_mm"));
                    mlp_h0_dyn.add(app_down_h[slot][0].create_run(y_buf_h[0], x_hid, proj_weights[l]));
                    mlp_h0_ptr = &mlp_h0_dyn;
                }
                mlp_h0_ptr->execute();

                sync_hbo(y_buf_h[1], 1, D, false);
                post_norm_resid_and_pack_next_range(residual_buffer.data() + (size_t)hr * D, y_buf_h[1].data(), w_pa,
                                                    x_hidden_h[1].data(), w_pf, 0, hr, lr0[1], ln[1], D);
                x_hidden_h[1].sync_range_to_device_exact(0, x_bytes(hr, D));
                mlp_h0_ptr->wait();

                xrt::runlist* mlp_h1_ptr = nullptr;
                if (can_cache) { mlp_h1_ptr = &cache.layers[l].mlp_rl[1]; }
                else {
                    mlp_h1_dyn = mgr->create_runlist();
                    mlp_h1_dyn.add(sw.make_run("mm_then_mm_glu"));
                    mlp_h1_dyn.add(app_glu_h[slot][1].create_run(x_hid, x_hidden_h[1], proj_weights[l]));
                    mlp_h1_dyn.add(sw.make_run("mm_glu_then_mm"));
                    mlp_h1_dyn.add(app_down_h[slot][1].create_run(y_buf_h[1], x_hid, proj_weights[l]));
                    mlp_h1_ptr = &mlp_h1_dyn;
                }
                mlp_h1_ptr->execute();

                if (use_cpu_pli) {
                    sync_hbo(y_buf_h[0], 0, D, false);
                    cpu_pli_fused_and_pack_next_range(
                        residual_buffer.data(), y_buf_h[0].data(), w_pff,
                        cpu_pli_gate_dp[l].data(), cpu_pli_up_dp[l].data(),
                        pli_embed_buffer.data(), (int)l, desc->num_hidden_layers,
                        w_pli, layer_scale[l], x_hidden_h[0].data(), rms_weights[l + 1].data(),
                        0, hr, lr0[0], ln[0], D, P);
                    x_hidden_h[0].sync_range_to_device_exact(0, x_bytes(hr, D));
                    mlp_h1_ptr->wait();
                    PROF_TICK("mlp.npu");

                    const bool next_last_kv = (l + 1 == n_ns - 1) && kv_last_supported;
                    const int next_slot = is_global_layer(layer_types[l + 1]) ? 1 : 0;
                    if (can_cache) { qkv_h0_ptr = &cache.layers[l + 1].qkv[0]; }
                    else {
                        qkv_h0_dyn = next_last_kv
                            ? app_kv_last_h[0].create_run(qkv_buf_h[0], x_hidden_h[0], proj_weights[l + 1])
                            : app_qkv_h[next_slot][0].create_run(qkv_buf_h[0], x_hidden_h[0], proj_weights[l + 1]);
                        qkv_h0_ptr = &qkv_h0_dyn;
                    }
                    qkv_h0_ptr->start();

                    sync_hbo(y_buf_h[1], 1, D, false);
                    cpu_pli_fused_and_pack_next_range(
                        residual_buffer.data() + (size_t)hr * D, y_buf_h[1].data(), w_pff,
                        cpu_pli_gate_dp[l].data(), cpu_pli_up_dp[l].data(),
                        pli_embed_buffer.data() + (size_t)hr * desc->num_hidden_layers * P, (int)l, desc->num_hidden_layers,
                        w_pli, layer_scale[l], x_hidden_h[1].data(), rms_weights[l + 1].data(),
                        0, hr, lr0[1], ln[1], D, P);
                    x_hidden_h[1].sync_range_to_device_exact(0, x_bytes(hr, D));
                    PROF_TICK("pli.cpu_h1");
                } else {
                    sync_hbo(y_buf_h[0], 0, D, false);
                    post_norm_resid_and_pack_next_range(residual_buffer.data(), y_buf_h[0].data(), w_pff,
                                                        x_hidden_h[0].data(), nullptr, 0, hr, lr0[0], ln[0], D);
                    x_hidden_h[0].sync_range_to_device_exact(0, x_bytes(hr, D));
                    mlp_h1_ptr->wait();
                    PROF_TICK("mlp.npu");

                    xrt::runlist pg_h0_dyn, pu_h1_dyn;
                    xrt::run pg_h1_dyn, pu_h0_dyn;
                    xrt::runlist* pg_h0_ptr = nullptr;
                    if (can_cache) { pg_h0_ptr = &cache.layers[l].pg_h0_rl; }
                    else {
                        pg_h0_dyn = mgr->create_runlist();
                        pg_h0_dyn.add(sw.make_run("mm_then_w16"));
                        pg_h0_dyn.add(app_pli_gate_h[0].create_run(pli_gate_y, x_hidden_h[0], w16_pli_gate[l]));
                        pg_h0_ptr = &pg_h0_dyn;
                    }
                    pg_h0_ptr->execute();

                    sync_hbo(y_buf_h[1], 1, D, false);
                    post_norm_resid_and_pack_next_range(residual_buffer.data() + (size_t)hr * D, y_buf_h[1].data(), w_pff,
                                                        x_hidden_h[1].data(), nullptr, 0, hr, lr0[1], ln[1], D);
                    x_hidden_h[1].sync_range_to_device_exact(0, x_bytes(hr, D));
                    pg_h0_ptr->wait();

                    xrt::run* pg_h1_ptr = can_cache ? &cache.layers[l].pg_h1 : &(pg_h1_dyn = app_pli_gate_h[1].create_run(pli_gate_y, x_hidden_h[1], w16_pli_gate[l]));
                    pg_h1_ptr->start();
                    sync_bf16_half(pli_gate_y, 0, hr, pli_gate_pad, false);
                    pli_mul_and_pack_range(x_pli.data(), pli_gate_y.data(), pli_gate_pad,
                                           pli_embed_buffer.data(), (int)l, desc->num_hidden_layers,
                                           0, hr, s.L_offset, s.L_effective, P);
                    x_pli.sync_range_to_device_exact(0, x_bytes(hr, P));
                    pg_h1_ptr->wait();
                    PROF_TICK("pli.gate.npu");

                    xrt::run* pu_h0_ptr = can_cache ? &cache.layers[l].pu_h0 : &(pu_h0_dyn = app_pli_up_h[0].create_run(y_buf_h[0], x_pli, w16_pli_up[l]));
                    pu_h0_ptr->start();
                    sync_bf16_half(pli_gate_y, hr, rows, pli_gate_pad, false);
                    pli_mul_and_pack_range(x_pli.data(), pli_gate_y.data(), pli_gate_pad,
                                           pli_embed_buffer.data(), (int)l, desc->num_hidden_layers,
                                           hr, rows, s.L_offset, s.L_effective, P);
                    x_pli.sync_range_to_device_exact(x_bytes(hr, P), x_bytes(hr, P));
                    pu_h0_ptr->wait();

                    xrt::runlist* pu_h1_ptr = nullptr;
                    if (can_cache) { pu_h1_ptr = &cache.layers[l].pu_h1_rl; }
                    else {
                        pu_h1_dyn = mgr->create_runlist();
                        pu_h1_dyn.add(app_pli_up_h[1].create_run(y_buf_h[1], x_pli, w16_pli_up[l]));
                        pu_h1_dyn.add(sw.make_run("w16_then_mm"));
                        pu_h1_ptr = &pu_h1_dyn;
                    }
                    pu_h1_ptr->execute();

                    sync_hbo(y_buf_h[0], 0, D, false);
                    pli_post_and_pack_next_qkv_range(residual_buffer.data(), y_buf_h[0].data(), w_pli, layer_scale[l],
                                                     x_hidden_h[0].data(), rms_weights[l + 1].data(),
                                                     0, hr, lr0[0], ln[0], D);
                    x_hidden_h[0].sync_range_to_device_exact(0, x_bytes(hr, D));
                    pu_h1_ptr->wait();
                    PROF_TICK("pli.up.npu");

                    const bool next_last_kv = (l + 1 == n_ns - 1) && kv_last_supported;
                    const int next_slot = is_global_layer(layer_types[l + 1]) ? 1 : 0;
                    if (can_cache) { qkv_h0_ptr = &cache.layers[l + 1].qkv[0]; }
                    else {
                        qkv_h0_dyn = next_last_kv
                            ? app_kv_last_h[0].create_run(qkv_buf_h[0], x_hidden_h[0], proj_weights[l + 1])
                            : app_qkv_h[next_slot][0].create_run(qkv_buf_h[0], x_hidden_h[0], proj_weights[l + 1]);
                        qkv_h0_ptr = &qkv_h0_dyn;
                    }
                    qkv_h0_ptr->start();

                    sync_hbo(y_buf_h[1], 1, D, false);
                    pli_post_and_pack_next_qkv_range(residual_buffer.data() + (size_t)hr * D, y_buf_h[1].data(), w_pli, layer_scale[l],
                                                     x_hidden_h[1].data(), rms_weights[l + 1].data(),
                                                     0, hr, lr0[1], ln[1], D);
                    x_hidden_h[1].sync_range_to_device_exact(0, x_bytes(hr, D));
                    PROF_TICK("pli.post_cpu");
                }
            }
            return;
        }

        // Single-batch fallback for rows == 512 (short prompts)
        pli_pre_post(pli_embed_buffer.data(), pli_down_y.data(), pli_down_pad, pli_in_norm,
                     s.L_offset, s.L_effective, n_ns, desc->num_hidden_layers, P, D);
        PROF_TICK("pli_pre.cpu");

        // Array is now cleanly in `mm` state!
        for (uint32_t l = 0; l < n_ns; l++) {
            const gemma4e_layer_type_t type = layer_types[l];
            const bool is_glob = is_global_layer(type);
            const int slot = is_glob ? 1 : 0;
            const int DH = desc->get_DH(type);
            const int DQ = desc->get_DQ(type);
            const int DK = desc->get_DK(type);
            const int DV = desc->get_DV(type);
            const uint32_t qkv_dim = (uint32_t)(DQ + DK + DV);

            const bf16* w_in   = rms_weights[l].data();
            const bf16* w_pa   = rms_weights[l].data() + D;
            const bf16* w_pf   = rms_weights[l].data() + 2 * D;
            const bf16* w_pff  = rms_weights[l].data() + 3 * D;
            const bf16* w_pli  = rope_rms_weights[l].data() + desc->get_post_pli_norm_offset(type);
            const bf16* q_norm = rope_rms_weights[l].data() + desc->get_q_norm_offset(type);
            const bf16* k_norm = rope_rms_weights[l].data() + desc->get_k_norm_offset(type);

            // 1. Input RMSNorm + pack (layer 0 only; layers 1..n_ns-1 already packed by previous layer's fused pli_post!)
            if (l == 0) {
                rms_norm_and_pack_x(x_hidden.data(), residual_buffer.data(), w_in, rows, s.L_offset, s.L_effective, D);
                x_hidden.sync_range_to_device_exact(0, x_bytes(rows, D));
                PROF_TICK("qkv.pack");
            }
            app_qkv[slot](qkv_buf, x_hidden, proj_weights[l]);
            qkv_buf.sync_range_from_device_exact((size_t)s.L_offset * qkv_dim * sizeof(bf16),
                                                 (size_t)s.L_effective * qkv_dim * sizeof(bf16));
            PROF_TICK("qkv.npu");

            // Last non-skip layer (l == n_ns - 1): only its KV cache is needed for all tokens; its 1-token
            // attention+O+MLP+PLI runs as the first step of _decode_shared_layers on layer.xclbin (exact, saves ~20 ms!).
            if (l == n_ns - 1) {
                buffer<bf16>& kv_pre = is_glob ? kv_cache_global_prefill : kv_cache_sliding_prefill;
                buffer<bf16>& kv_dec = kv_caches[l];
                process_qkv_and_scatter(qkv_buf.data(), qkv_dim, q_buffer.data(), kv_pre.data(), kv_dec.data(),
                                        MAX_L, desc->SLIDING_LENGTH, is_glob, q_norm, k_norm,
                                        is_glob ? cos_glob.data() : cos_swa.data(),
                                        is_glob ? sin_glob.data() : sin_swa.data(),
                                        DH, DQ, DK, DV, s.L_offset, s.L_begin, s.L_effective);
                if (is_glob) {
                    const size_t v_base = (size_t)MAX_L * DK * sizeof(bf16);
                    kv_dec.sync_range_to_device_exact((size_t)s.L_begin * DK * sizeof(bf16), (size_t)s.L_effective * DK * sizeof(bf16));
                    kv_dec.sync_range_to_device_exact(v_base + (size_t)s.L_begin * DV * sizeof(bf16), (size_t)s.L_effective * DV * sizeof(bf16));
                } else {
                    kv_dec.sync_to_device();
                }
                PROF_TICK("qkv.rope_sync");
                break;
            }

            // 2. Copy existing KV history (only when L_begin > 0) + fused RoPE/RMSNorm & KV scatter
            buffer<bf16>& kv_pre = is_glob ? kv_cache_global_prefill : kv_cache_sliding_prefill;
            buffer<bf16>& kv_dec = kv_caches[l];
            if (is_glob) {
                if (s.L_begin > 0) {
                    const size_t v_base = (size_t)MAX_L * DK * sizeof(bf16);
                    kv_dec.sync_range_from_device_exact(0, (size_t)s.L_begin * DK * sizeof(bf16));
                    kv_dec.sync_range_from_device_exact(v_base, (size_t)s.L_begin * DV * sizeof(bf16));
                    std::memcpy(kv_pre.data(), kv_dec.data(), (size_t)s.L_begin * DK * sizeof(bf16));
                    std::memcpy(kv_pre.data() + (size_t)MAX_L * DK, kv_dec.data() + (size_t)MAX_L * DK, (size_t)s.L_begin * DV * sizeof(bf16));
                }
            } else {
                const int S = desc->SLIDING_LENGTH;
                const int in_mem = std::max(0, s.L_begin - S);
                const int part1 = in_mem - s.sliding_l_begin;
                const int part2 = s.L_begin - in_mem;
                if (part1 > 0) {
                    std::memset(kv_pre.data() + (size_t)s.sliding_l_begin * DK, 0, (size_t)part1 * DK * sizeof(bf16));
                    std::memset(kv_pre.data() + (size_t)MAX_L * DK + (size_t)s.sliding_l_begin * DV, 0, (size_t)part1 * DV * sizeof(bf16));
                }
                if (part2 > 0) {
                    kv_dec.sync_from_device();
                    for (int i = 0; i < part2; i++) {
                        const int ring = (in_mem + i) % S;
                        std::memcpy(kv_pre.data() + (size_t)(in_mem + i) * DK, kv_dec.data() + (size_t)ring * DK, (size_t)DK * sizeof(bf16));
                        std::memcpy(kv_pre.data() + (size_t)MAX_L * DK + (size_t)(in_mem + i) * DV, kv_dec.data() + (size_t)S * DK + (size_t)ring * DV, (size_t)DV * sizeof(bf16));
                    }
                }
            }
            process_qkv_and_scatter(qkv_buf.data(), qkv_dim, q_buffer.data(), kv_pre.data(), kv_dec.data(),
                                    MAX_L, desc->SLIDING_LENGTH, is_glob, q_norm, k_norm,
                                    is_glob ? cos_glob.data() : cos_swa.data(),
                                    is_glob ? sin_glob.data() : sin_swa.data(),
                                    DH, DQ, DK, DV, s.L_offset, s.L_begin, s.L_effective);
            // Sync Q and prefill KV ranges (fenced!); overlap decode KV cache sync with NPU attention!
            q_buffer.sync_range_to_device_exact((size_t)s.L_offset * DQ * sizeof(bf16),
                                                (size_t)s.L_effective * DQ * sizeof(bf16));
            if (is_glob) {
                const size_t v_base = (size_t)MAX_L * DK * sizeof(bf16);
                const size_t k_all  = (size_t)(s.L_begin + s.L_effective) * DK * sizeof(bf16);
                const size_t v_all  = (size_t)(s.L_begin + s.L_effective) * DV * sizeof(bf16);
                kv_pre.sync_range_to_device_exact(0, k_all);
                kv_pre.sync_range_to_device_exact(v_base, v_all);
                global_scratch_rows = std::max(global_scratch_rows, (size_t)(s.L_begin + s.L_effective));
            } else {
                const size_t sr = (size_t)(s.L_end_chunked - s.sliding_l_begin);
                const size_t ko = (size_t)s.sliding_l_begin * DK * sizeof(bf16);
                const size_t vo = (size_t)MAX_L * DK * sizeof(bf16) + (size_t)s.sliding_l_begin * DV * sizeof(bf16);
                kv_pre.sync_range_to_device_exact(ko, sr * DK * sizeof(bf16));
                kv_pre.sync_range_to_device_exact(vo, sr * DV * sizeof(bf16));
                sliding_scratch_rows = std::max(sliding_scratch_rows, (size_t)(s.L_begin + s.L_effective));
            }
            PROF_TICK("qkv.rope_sync");

            // 3. Attention (warm switch mm -> swa/attn -> mm), overlapping kv_dec sync on CPU!
            {
                xrt::runlist rl = mgr->create_runlist();
                if (is_glob) {
                    rl.add(sw.make_run("mm_then_attn"));
                    rl.add(app_attn.create_run(attn_out_buffer, q_buffer, kv_pre));
                    rl.add(sw.make_run("attn_then_mm"));
                } else {
                    rl.add(sw.make_run("mm_then_swa"));
                    rl.add(app_swa.create_run(attn_out_buffer, q_buffer, kv_pre));
                    rl.add(sw.make_run("swa_then_mm"));
                }
                rl.execute();
                if (is_glob) {
                    const size_t v_base = (size_t)MAX_L * DK * sizeof(bf16);
                    kv_dec.sync_range_to_device_exact((size_t)s.L_begin * DK * sizeof(bf16), (size_t)s.L_effective * DK * sizeof(bf16));
                    kv_dec.sync_range_to_device_exact(v_base + (size_t)s.L_begin * DV * sizeof(bf16), (size_t)s.L_effective * DV * sizeof(bf16));
                } else {
                    kv_dec.sync_to_device();
                }
                rl.wait();
            }
            attn_out_buffer.sync_range_from_device_exact((size_t)s.L_offset * DQ * sizeof(bf16),
                                                         (size_t)s.L_effective * DQ * sizeof(bf16));
            PROF_TICK(is_glob ? "attn.global" : "attn.swa");

            // 4. Pack attn_out -> O proj on mm
            pack_x_bf16(x_attn.data(), attn_out_buffer.data(), rows, s.L_offset, s.L_effective, DQ);
            x_attn.sync_range_to_device_exact(0, x_bytes(rows, DQ));
            PROF_TICK("o.pack");
            app_o[slot](y_buf, x_attn, proj_weights[l]);
            y_buf.sync_range_from_device_exact((size_t)s.L_offset * D * sizeof(bf16),
                                               (size_t)s.L_effective * D * sizeof(bf16));
            PROF_TICK("o.npu");

            // 5. Fused post-attn norm + residual + pre-ffn norm + pack -> GeGLU (act=7) + DOWN (x_hid) in ONE runlist!
            post_norm_resid_and_pack_next(residual_buffer.data(), y_buf.data(), w_pa,
                                          x_hidden.data(), w_pf, rows, s.L_offset, s.L_effective, D);
            x_hidden.sync_range_to_device_exact(0, x_bytes(rows, D));
            PROF_TICK("mlp.norm_pack");
            {
                xrt::runlist rl = mgr->create_runlist();
                rl.add(sw.make_run("mm_then_mm_glu"));
                rl.add(app_glu[slot].create_run(x_hid, x_hidden, proj_weights[l]));
                rl.add(sw.make_run("mm_glu_then_mm"));
                rl.add(app_down[slot].create_run(y_buf, x_hid, proj_weights[l]));
                rl.execute();
                rl.wait();
            }
            y_buf.sync_range_from_device_exact((size_t)s.L_offset * D * sizeof(bf16),
                                               (size_t)s.L_effective * D * sizeof(bf16));
            PROF_TICK("mlp.npu");

            // 6. Fused post-ffn norm + residual + pack raw residual -> PLI gate (w16) -> mul+pack -> PLI up (w16)
            post_norm_resid_and_pack_next(residual_buffer.data(), y_buf.data(), w_pff,
                                          x_hidden.data(), nullptr, rows, s.L_offset, s.L_effective, D);
            x_hidden.sync_range_to_device_exact(0, x_bytes(rows, D));
            PROF_TICK("pli.norm_pack");
            {
                xrt::runlist rl = mgr->create_runlist();
                rl.add(sw.make_run("mm_then_w16"));
                rl.add(app_pli_gate.create_run(pli_gate_y, x_hidden, w16_pli_gate[l]));
                rl.execute();
                rl.wait();
            }
            pli_gate_y.sync_range_from_device_exact((size_t)s.L_offset * pli_gate_pad * sizeof(bf16),
                                                    (size_t)s.L_effective * pli_gate_pad * sizeof(bf16));
            PROF_TICK("pli.gate.npu");

            pli_mul_and_pack(x_pli.data(), pli_gate_y.data(), pli_gate_pad,
                             pli_embed_buffer.data(), (int)l, desc->num_hidden_layers,
                             rows, s.L_offset, s.L_effective, P);
            x_pli.sync_range_to_device_exact(0, x_bytes(rows, P));
            PROF_TICK("pli.mul_pack");
            {
                xrt::runlist rl = mgr->create_runlist();
                rl.add(app_pli_up.create_run(y_buf, x_pli, w16_pli_up[l]));
                rl.add(sw.make_run("w16_then_mm"));
                rl.execute();
                rl.wait();
            }
            y_buf.sync_range_from_device_exact((size_t)s.L_offset * D * sizeof(bf16),
                                               (size_t)s.L_effective * D * sizeof(bf16));
            PROF_TICK("pli.up.npu");

            if (l + 1 < n_ns) {
                // Fuse PLI epilogue + next layer's input RMSNorm + bfp16 pack in one pass
                pli_post_and_pack_next_qkv(residual_buffer.data(), y_buf.data(), w_pli, layer_scale[l],
                                           x_hidden.data(), rms_weights[l + 1].data(),
                                           rows, s.L_offset, s.L_effective, D);
                x_hidden.sync_range_to_device_exact(0, x_bytes(rows, D));
            } else {
                // Last non-skip layer only needs the final token row for _decode_shared_layers!
                pli_post_norm_resid_scale(residual_buffer.data(), y_buf.data(), w_pli, layer_scale[l],
                                          s.L_offset + s.L_effective - 1, 1, D);
            }
            PROF_TICK("pli.post_cpu");
        }
    }
#endif
};

} // namespace gemma4e_acc16
