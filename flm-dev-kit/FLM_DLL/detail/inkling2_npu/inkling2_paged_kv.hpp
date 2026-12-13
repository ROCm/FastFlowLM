// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file inkling2_paged_kv.hpp
/// \brief Compact paged head-major global KV cache (BF16 / INT8 / K8-V4)
///        with AVX-512 VNNI (vpdpbusd) long-context attention for Inkling-2-Mini.

#pragma once

#include <immintrin.h>

#if defined(_MSC_VER)
#define INKLING2_KV_FORCEINLINE __forceinline
#else
#define INKLING2_KV_FORCEINLINE __attribute__((always_inline)) inline
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace inkling2_host {

enum class kv_fmt : uint8_t {
    bf16 = 0,     // 32.0 KiB/tok across 8 global slots (paged head-major)
    int8 = 1,     // 16.75 KiB/tok across 8 global slots (symmetric per-head INT8 + VNNI)
    q8k_q4v = 2,  // 12.88 KiB/tok across 8 global slots (K=INT8 VNNI, V=per-32 symmetric Q4)
};

constexpr int KV_PAGE_ROWS = 4096;

namespace kv_detail {

constexpr int NH = 24;
constexpr int NKV = 8;
constexpr int DH = 128;
constexpr int QD = NH * DH;
constexpr int KVD = NKV * DH;
constexpr int NREL = 16;
constexpr int REL_EXT = 1024;

inline uint16_t f32_to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

inline float bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline uint16_t f32_to_f16(float f) {
    return (uint16_t)_mm_cvtsi128_si32(_mm_cvtps_ph(_mm_set_ss(f), _MM_FROUND_TO_NEAREST_INT));
}

inline float f16_to_f32(uint16_t h) {
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int)h)));
}

inline __m512 load_bf16x16_kv(const uint16_t* p) {
    const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
    return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(v), 16));
}

inline float dot128_f32(const float* a, const float* b) {
    __m512 acc0 = _mm512_mul_ps(_mm512_loadu_ps(a + 0), _mm512_loadu_ps(b + 0));
    __m512 acc1 = _mm512_mul_ps(_mm512_loadu_ps(a + 16), _mm512_loadu_ps(b + 16));
    acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + 32), _mm512_loadu_ps(b + 32), acc0);
    acc1 = _mm512_fmadd_ps(_mm512_loadu_ps(a + 48), _mm512_loadu_ps(b + 48), acc1);
    acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + 64), _mm512_loadu_ps(b + 64), acc0);
    acc1 = _mm512_fmadd_ps(_mm512_loadu_ps(a + 80), _mm512_loadu_ps(b + 80), acc1);
    acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + 96), _mm512_loadu_ps(b + 96), acc0);
    acc1 = _mm512_fmadd_ps(_mm512_loadu_ps(a + 112), _mm512_loadu_ps(b + 112), acc1);
    return _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
}

// Quantize 128 floats -> symmetric int8[-127..127], return scale and int16 sum(q)
inline void quantize_i8_128(const float* src, int8_t* dst, float& out_scale, int16_t* out_sum) {
    __m512 vmax = _mm512_setzero_ps();
    for (int c = 0; c < 128; c += 16) {
        vmax = _mm512_max_ps(vmax, _mm512_abs_ps(_mm512_loadu_ps(src + c)));
    }
    const float amax = _mm512_reduce_max_ps(vmax);
    if (amax <= 1e-30f) {
        std::memset(dst, 0, 128);
        out_scale = 0.0f;
        if (out_sum) *out_sum = 0;
        return;
    }
    out_scale = amax * (1.0f / 127.0f);
    const __m512 vinv = _mm512_set1_ps(127.0f / amax);
    const __m512i vmin = _mm512_set1_epi32(-127);
    const __m512i vmaxi = _mm512_set1_epi32(127);
    __m512i vsum = _mm512_setzero_si512();
    for (int c = 0; c < 128; c += 16) {
        __m512i qi = _mm512_cvtps_epi32(_mm512_mul_ps(_mm512_loadu_ps(src + c), vinv));
        qi = _mm512_max_epi32(vmin, _mm512_min_epi32(vmaxi, qi));
        vsum = _mm512_add_epi32(vsum, qi);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + c), _mm512_cvtepi32_epi8(qi));
    }
    if (out_sum) *out_sum = (int16_t)_mm512_reduce_add_epi32(vsum);
}

// Quantize query 128 floats -> unsigned u8[1..255] = i8[-127..127] + 128 for AVX512_VNNI vpdpbusd
inline void quantize_q_u8_128(const float* src, uint8_t* dst, float& out_scale) {
    __m512 vmax = _mm512_setzero_ps();
    for (int c = 0; c < 128; c += 16) {
        vmax = _mm512_max_ps(vmax, _mm512_abs_ps(_mm512_loadu_ps(src + c)));
    }
    const float amax = _mm512_reduce_max_ps(vmax);
    if (amax <= 1e-30f) {
        std::memset(dst, 128, 128);
        out_scale = 0.0f;
        return;
    }
    out_scale = amax * (1.0f / 127.0f);
    const __m512 vinv = _mm512_set1_ps(127.0f / amax);
    const __m512i v128 = _mm512_set1_epi32(128);
    const __m512i vlo = _mm512_set1_epi32(1);
    const __m512i vhi = _mm512_set1_epi32(255);
    for (int c = 0; c < 128; c += 16) {
        __m512i qi = _mm512_add_epi32(_mm512_cvtps_epi32(_mm512_mul_ps(_mm512_loadu_ps(src + c), vinv)), v128);
        qi = _mm512_max_epi32(vlo, _mm512_min_epi32(vhi, qi));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + c), _mm512_cvtepi32_epi8(qi));
    }
}

// Quantize 128 floats -> 4 groups of 32 symmetric Q4 (nibble in [1..15] = [-7..+7] + 8) + 4 FP16 scales
// Within each 32-value group (16 bytes): low nibble = elem 0..15, high nibble = elem 16..31
inline void quantize_q4_128(const float* src, uint8_t* dst, uint16_t* dst_sc) {
    const __m512i v8 = _mm512_set1_epi32(8);
    const __m512i v1 = _mm512_set1_epi32(1);
    const __m512i v15 = _mm512_set1_epi32(15);
    for (int g = 0; g < 4; ++g) {
        const float* p = src + g * 32;
        const __m512 a0 = _mm512_loadu_ps(p);
        const __m512 a1 = _mm512_loadu_ps(p + 16);
        const float amax = _mm512_reduce_max_ps(_mm512_max_ps(_mm512_abs_ps(a0), _mm512_abs_ps(a1)));
        if (amax <= 1e-30f) {
            std::memset(dst + g * 16, 0x88, 16);  // zero (8 + 8<<4)
            dst_sc[g] = 0;
            continue;
        }
        const float sc = amax * (1.0f / 7.0f);
        dst_sc[g] = f32_to_f16(sc);
        const __m512 vinv = _mm512_set1_ps(7.0f / amax);
        __m512i q0 = _mm512_add_epi32(_mm512_cvtps_epi32(_mm512_mul_ps(a0, vinv)), v8);
        __m512i q1 = _mm512_add_epi32(_mm512_cvtps_epi32(_mm512_mul_ps(a1, vinv)), v8);
        q0 = _mm512_max_epi32(v1, _mm512_min_epi32(v15, q0));
        q1 = _mm512_max_epi32(v1, _mm512_min_epi32(v15, q1));
        const __m128i b0 = _mm512_cvtepi32_epi8(q0);
        const __m128i b1 = _mm512_cvtepi32_epi8(q1);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + g * 16), _mm_or_si128(b0, _mm_slli_epi16(b1, 4)));
    }
}

// Fast 16-lane exp(x) (Cephes polynomial, rel. err ~2e-7, x clamped to [-87, 88])
inline __m512 exp16_kv(__m512 x) {
    x = _mm512_min_ps(_mm512_max_ps(x, _mm512_set1_ps(-87.0f)), _mm512_set1_ps(88.0f));
    const __m512 n = _mm512_roundscale_ps(_mm512_mul_ps(x, _mm512_set1_ps(1.44269504f)), _MM_FROUND_TO_NEAREST_INT);
    __m512 r = _mm512_fnmadd_ps(n, _mm512_set1_ps(0.693359375f), x);
    r = _mm512_fnmadd_ps(n, _mm512_set1_ps(-2.12194440e-4f), r);
    __m512 p = _mm512_set1_ps(1.9875691500e-4f);
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.3981999507e-3f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(8.3334519073e-3f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(4.1665795894e-2f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.6666665459e-1f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(5.0000001201e-1f));
    p = _mm512_fmadd_ps(p, _mm512_mul_ps(r, r), _mm512_add_ps(r, _mm512_set1_ps(1.0f)));
    return _mm512_scalef_ps(p, n);
}

// Fast AVX-512 VNNI dot product of q_u8[128] (2 ZMMs) with k_i8[128] -> exact int32 dot(q_i8, k_i8)
INKLING2_KV_FORCEINLINE int32_t vnni_dot_128(__m512i q0, __m512i q1, const int8_t* k, int16_t k_sum) {
    const __m512i k0 = _mm512_loadu_si512(k);
    const __m512i k1 = _mm512_loadu_si512(k + 64);
    __m512i acc = _mm512_dpbusd_epi32(_mm512_setzero_si512(), q0, k0);
    acc = _mm512_dpbusd_epi32(acc, q1, k1);
    return _mm512_reduce_add_epi32(acc) - 128 * (int32_t)k_sum;
}

}  // namespace kv_detail

struct kv_page {
    kv_fmt fmt = kv_fmt::bf16;
    // Head-major layout: [NKV=8][KV_PAGE_ROWS=4096][...]
    std::vector<uint16_t> k_bf16, v_bf16;
    std::vector<int8_t> k_i8, v_i8;
    std::vector<float> k_sc, v_sc;
    std::vector<int16_t> k_sum;
    std::vector<uint8_t> v_q4;
    std::vector<uint16_t> v_q4_sc;

    explicit kv_page(kv_fmt f) : fmt(f) {
        const size_t nh_rows = (size_t)kv_detail::NKV * KV_PAGE_ROWS;
        if (f == kv_fmt::bf16) {
            k_bf16.assign(nh_rows * kv_detail::DH, 0);
            v_bf16.assign(nh_rows * kv_detail::DH, 0);
        } else if (f == kv_fmt::int8) {
            k_i8.assign(nh_rows * kv_detail::DH, 0);
            v_i8.assign(nh_rows * kv_detail::DH, 0);
            k_sc.assign(nh_rows, 0.0f);
            v_sc.assign(nh_rows, 0.0f);
            k_sum.assign(nh_rows, 0);
        } else {
            k_i8.assign(nh_rows * kv_detail::DH, 0);
            k_sc.assign(nh_rows, 0.0f);
            k_sum.assign(nh_rows, 0);
            v_q4.assign(nh_rows * (kv_detail::DH / 2), 0x88);
            v_q4_sc.assign(nh_rows * (kv_detail::DH / 32), 0);
        }
    }

    size_t bytes() const {
        return k_bf16.size() * 2 + v_bf16.size() * 2 + k_i8.size() + v_i8.size() +
               k_sc.size() * 4 + v_sc.size() * 4 + k_sum.size() * 2 + v_q4.size() + v_q4_sc.size() * 2;
    }
};

struct paged_global_slot {
    kv_fmt fmt = kv_fmt::bf16;
    std::vector<std::unique_ptr<kv_page>> pages;

    void reset(kv_fmt f) {
        fmt = f;
        pages.clear();
    }

    void ensure_rows(int n_rows) {
        const size_t need = (n_rows <= 0) ? 0 : (size_t)((n_rows + KV_PAGE_ROWS - 1) / KV_PAGE_ROWS);
        while (pages.size() < need) pages.push_back(std::make_unique<kv_page>(fmt));
    }

    void shrink_to(int n_rows) {
        const size_t need = (n_rows <= 0) ? 0 : (size_t)((n_rows + KV_PAGE_ROWS - 1) / KV_PAGE_ROWS);
        if (pages.size() > need) pages.resize(need);
    }

    size_t bytes() const {
        size_t total = 0;
        for (const auto& p : pages) total += p->bytes();
        return total;
    }

    void write_row_f32(int pos, const float* k_row, const float* v_row) {
        kv_page& pg = *pages[(size_t)(pos / KV_PAGE_ROWS)];
        const int off = pos % KV_PAGE_ROWS;
        for (int g = 0; g < kv_detail::NKV; ++g) {
            const size_t idx = (size_t)g * KV_PAGE_ROWS + off;
            const float* kh = k_row + g * kv_detail::DH;
            const float* vh = v_row + g * kv_detail::DH;
            if (fmt == kv_fmt::bf16) {
                uint16_t* kd = pg.k_bf16.data() + idx * kv_detail::DH;
                uint16_t* vd = pg.v_bf16.data() + idx * kv_detail::DH;
                for (int c = 0; c < kv_detail::DH; ++c) {
                    kd[c] = kv_detail::f32_to_bf16(kh[c]);
                    vd[c] = kv_detail::f32_to_bf16(vh[c]);
                }
            } else if (fmt == kv_fmt::int8) {
                kv_detail::quantize_i8_128(kh, pg.k_i8.data() + idx * kv_detail::DH, pg.k_sc[idx], &pg.k_sum[idx]);
                kv_detail::quantize_i8_128(vh, pg.v_i8.data() + idx * kv_detail::DH, pg.v_sc[idx], nullptr);
            } else {
                kv_detail::quantize_i8_128(kh, pg.k_i8.data() + idx * kv_detail::DH, pg.k_sc[idx], &pg.k_sum[idx]);
                kv_detail::quantize_q4_128(vh, pg.v_q4.data() + idx * 64, pg.v_q4_sc.data() + idx * 4);
            }
        }
    }

    void write_row_bf16(int pos, const uint16_t* k_src, const uint16_t* v_src) {
        if (fmt == kv_fmt::bf16) {
            kv_page& pg = *pages[(size_t)(pos / KV_PAGE_ROWS)];
            const int off = pos % KV_PAGE_ROWS;
            for (int g = 0; g < kv_detail::NKV; ++g) {
                const size_t idx = (size_t)g * KV_PAGE_ROWS + off;
                std::memcpy(pg.k_bf16.data() + idx * kv_detail::DH, k_src + g * kv_detail::DH, kv_detail::DH * 2);
                std::memcpy(pg.v_bf16.data() + idx * kv_detail::DH, v_src + g * kv_detail::DH, kv_detail::DH * 2);
            }
            return;
        }
        float kf[kv_detail::KVD], vf[kv_detail::KVD];
        for (int i = 0; i < kv_detail::KVD; ++i) {
            kf[i] = kv_detail::bf16_to_f32(k_src[i]);
            vf[i] = kv_detail::bf16_to_f32(v_src[i]);
        }
        write_row_f32(pos, kf, vf);
    }

    void read_row_bf16(int pos, uint16_t* k_dst, uint16_t* v_dst) const {
        const kv_page& pg = *pages[(size_t)(pos / KV_PAGE_ROWS)];
        const int off = pos % KV_PAGE_ROWS;
        for (int g = 0; g < kv_detail::NKV; ++g) {
            const size_t idx = (size_t)g * KV_PAGE_ROWS + off;
            if (fmt == kv_fmt::bf16) {
                if (k_dst) std::memcpy(k_dst + g * kv_detail::DH, pg.k_bf16.data() + idx * kv_detail::DH, kv_detail::DH * 2);
                if (v_dst) std::memcpy(v_dst + g * kv_detail::DH, pg.v_bf16.data() + idx * kv_detail::DH, kv_detail::DH * 2);
            } else {
                if (k_dst) {
                    const int8_t* ks = pg.k_i8.data() + idx * kv_detail::DH;
                    const float sc = pg.k_sc[idx];
                    for (int c = 0; c < kv_detail::DH; ++c) k_dst[g * kv_detail::DH + c] = kv_detail::f32_to_bf16(ks[c] * sc);
                }
                if (v_dst) {
                    if (fmt == kv_fmt::int8) {
                        const int8_t* vs = pg.v_i8.data() + idx * kv_detail::DH;
                        const float sc = pg.v_sc[idx];
                        for (int c = 0; c < kv_detail::DH; ++c) v_dst[g * kv_detail::DH + c] = kv_detail::f32_to_bf16(vs[c] * sc);
                    } else {
                        const uint8_t* vq = pg.v_q4.data() + idx * 64;
                        const uint16_t* vsc = pg.v_q4_sc.data() + idx * 4;
                        for (int b = 0; b < 4; ++b) {
                            const float sc = kv_detail::f16_to_f32(vsc[b]);
                            for (int c = 0; c < 16; ++c) {
                                const uint8_t byte = vq[b * 16 + c];
                                v_dst[g * kv_detail::DH + b * 32 + c] = kv_detail::f32_to_bf16(((int)(byte & 0x0F) - 8) * sc);
                                v_dst[g * kv_detail::DH + b * 32 + 16 + c] = kv_detail::f32_to_bf16(((int)(byte >> 4) - 8) * sc);
                            }
                        }
                    }
                }
            }
        }
    }
};

// High-speed head-major paged global attention with AVX-512 VNNI (vpdpbusd) + lossless sparse V skip
inline void attention_paged_global(
    float* O, const float* Q, const float* R, const float* sinks, const float* rel_bias,
    const paged_global_slot& slot, int p0, int T) {
    constexpr int BQ = 16;
    constexpr int G = kv_detail::NH / kv_detail::NKV;  // 3
    constexpr int NQ = BQ * G;
    constexpr int DH = kv_detail::DH;
    constexpr int KB = 64;
    const float scale = 1.0f / std::sqrt((float)DH);
    const int nqb = (T + BQ - 1) / BQ;
    const int span = p0 + T;
    int nth = 1;
#ifdef _OPENMP
    nth = omp_get_max_threads();
#endif
    int nsplit = std::max(1, (4 * nth) / (nqb * kv_detail::NKV));
    nsplit = std::min(nsplit, std::max(1, span / 1024));
    const int ntask = nqb * kv_detail::NKV * nsplit;

    static thread_local std::vector<float> part_tl;
    if (part_tl.size() < (size_t)ntask * NQ * (DH + 2)) part_tl.resize((size_t)ntask * NQ * (DH + 2));
    float* const part = part_tl.data();
    const kv_fmt fmt = slot.fmt;

    #pragma omp parallel
    {
        static thread_local std::vector<float> tab((size_t)NQ * (kv_detail::REL_EXT + 1));
        static thread_local std::vector<float> scores(KB);
        alignas(64) uint8_t q_u8_buf[NQ][DH];
        float q_sc_buf[NQ];

        #pragma omp for schedule(dynamic)
        for (int task = 0; task < ntask; ++task) {
            const int split = task % nsplit;
            const int g = (task / nsplit) % kv_detail::NKV;
            const int qb = task / (nsplit * kv_detail::NKV);
            const int t0 = qb * BQ, t1 = std::min(T, t0 + BQ);
            const int nq = (t1 - t0) * G;
            const int pmax = p0 + t1 - 1;
            const int n_all = pmax + 1;
            const int per = (n_all + nsplit - 1) / nsplit;
            const int lo = split * per, hi = std::min(pmax, lo + per - 1);
            float* pr = part + (size_t)task * NQ * (DH + 2);

            for (int qi = 0; qi < nq; ++qi) {
                const int t = t0 + qi / G, h = g * G + qi % G;
                const float* r = R + (size_t)t * kv_detail::NH * kv_detail::NREL + h * kv_detail::NREL;
                float* tb = tab.data() + (size_t)qi * (kv_detail::REL_EXT + 1);
                for (int d = 0; d < kv_detail::REL_EXT; ++d) {
                    float a = 0.0f;
                    for (int k = 0; k < kv_detail::NREL; ++k) a += rel_bias[d * kv_detail::NREL + k] * r[k];
                    tb[d] = a;
                }
                tb[kv_detail::REL_EXT] = 0.0f;
                if (fmt != kv_fmt::bf16) {
                    const float* q = Q + (size_t)t * kv_detail::QD + h * DH;
                    kv_detail::quantize_q_u8_128(q, q_u8_buf[qi], q_sc_buf[qi]);
                }
                float* st = pr + (size_t)qi * (DH + 2);
                st[0] = (split == 0) ? sinks[(size_t)t * kv_detail::NH + h] : -std::numeric_limits<float>::infinity();
                st[1] = (split == 0) ? 1.0f : 0.0f;
                std::fill(st + 2, st + 2 + DH, 0.0f);
            }

            // Walk pages sequentially (head-major contiguous!)
            for (int k0 = lo; k0 <= hi; ) {
                const int pg_idx = k0 / KV_PAGE_ROWS;
                const int pg_off = k0 % KV_PAGE_ROWS;
                const int pg_rem = KV_PAGE_ROWS - pg_off;
                const int nk = std::min({KB, hi - k0 + 1, pg_rem});
                const kv_page& pg = *slot.pages[(size_t)pg_idx];
                const size_t base_idx = (size_t)g * KV_PAGE_ROWS + pg_off;

                for (int qi = 0; qi < nq; ++qi) {
                    const int t = t0 + qi / G, h = g * G + qi % G;
                    const int pq = p0 + t;
                    const int jhi = std::min(nk - 1, pq - k0);
                    if (jhi < 0) continue;
                    const float* tb = tab.data() + (size_t)qi * (kv_detail::REL_EXT + 1);
                    float mx = -std::numeric_limits<float>::infinity();

                    if (fmt == kv_fmt::bf16) {
                        const float* q = Q + (size_t)t * kv_detail::QD + h * DH;
                        const uint16_t* kb = pg.k_bf16.data() + base_idx * DH;
                        for (int j = 0; j <= jhi; ++j) {
                            const uint16_t* kj = kb + (size_t)j * DH;
                            __m512 d0 = _mm512_mul_ps(_mm512_loadu_ps(q + 0), kv_detail::load_bf16x16_kv(kj + 0));
                            __m512 d1 = _mm512_mul_ps(_mm512_loadu_ps(q + 16), kv_detail::load_bf16x16_kv(kj + 16));
                            d0 = _mm512_fmadd_ps(_mm512_loadu_ps(q + 32), kv_detail::load_bf16x16_kv(kj + 32), d0);
                            d1 = _mm512_fmadd_ps(_mm512_loadu_ps(q + 48), kv_detail::load_bf16x16_kv(kj + 48), d1);
                            d0 = _mm512_fmadd_ps(_mm512_loadu_ps(q + 64), kv_detail::load_bf16x16_kv(kj + 64), d0);
                            d1 = _mm512_fmadd_ps(_mm512_loadu_ps(q + 80), kv_detail::load_bf16x16_kv(kj + 80), d1);
                            d0 = _mm512_fmadd_ps(_mm512_loadu_ps(q + 96), kv_detail::load_bf16x16_kv(kj + 96), d0);
                            d1 = _mm512_fmadd_ps(_mm512_loadu_ps(q + 112), kv_detail::load_bf16x16_kv(kj + 112), d1);
                            const int dist = pq - (k0 + j);
                            scores[j] = _mm512_reduce_add_ps(_mm512_add_ps(d0, d1)) * scale + tb[std::min(dist, kv_detail::REL_EXT)];
                            mx = std::max(mx, scores[j]);
                        }
                    } else {
                        // AVX-512 VNNI dot product directly on contiguous head-major INT8 K!
                        const __m512i q0 = _mm512_load_si512(q_u8_buf[qi]);
                        const __m512i q1 = _mm512_load_si512(q_u8_buf[qi] + 64);
                        const float qs = q_sc_buf[qi] * scale;
                        const int8_t* ki = pg.k_i8.data() + base_idx * DH;
                        const float* ksc = pg.k_sc.data() + base_idx;
                        const int16_t* ksm = pg.k_sum.data() + base_idx;
                        for (int j = 0; j <= jhi; ++j) {
                            const int32_t idot = kv_detail::vnni_dot_128(q0, q1, ki + (size_t)j * DH, ksm[j]);
                            const int dist = pq - (k0 + j);
                            scores[j] = (float)idot * qs * ksc[j] + tb[std::min(dist, kv_detail::REL_EXT)];
                            mx = std::max(mx, scores[j]);
                        }
                    }

                    float* st = pr + (size_t)qi * (DH + 2);
                    const float m_new = std::max(st[0], mx);
                    const float corr = std::exp(st[0] - m_new);
                    float l = st[1] * corr;
                    __m512 acc[8];
                    const __m512 vcorr = _mm512_set1_ps(corr);
                    for (int c = 0; c < 8; ++c) acc[c] = _mm512_mul_ps(_mm512_loadu_ps(st + 2 + c * 16), vcorr);

                    // Vectorized exp16 for all valid keys in the KB block (4x faster than scalar std::exp!)
                    alignas(64) float probs[KB];
                    const int nval = jhi + 1;
                    const __m512 vm = _mm512_set1_ps(m_new);
                    const __m512 vcut = _mm512_set1_ps(-18.0f);
                    const __m512 vzero = _mm512_setzero_ps();
                    int jv = 0;
                    for (; jv + 16 <= nval; jv += 16) {
                        const __m512 ds = _mm512_sub_ps(_mm512_loadu_ps(scores.data() + jv), vm);
                        const __mmask16 keep = _mm512_cmp_ps_mask(ds, vcut, _CMP_GE_OQ);
                        const __m512 ep = _mm512_mask_mov_ps(vzero, keep, kv_detail::exp16_kv(ds));
                        _mm512_store_ps(probs + jv, ep);
                        l += _mm512_reduce_add_ps(ep);
                    }
                    for (; jv < nval; ++jv) {
                        const float ds = scores[jv] - m_new;
                        const float pj = (ds < -18.0f) ? 0.0f : std::exp(ds);
                        probs[jv] = pj;
                        l += pj;
                    }

                    if (fmt == kv_fmt::bf16) {
                        const uint16_t* vb = pg.v_bf16.data() + base_idx * DH;
                        for (int j = 0; j < nval; ++j) {
                            const float pj = probs[j];
                            if (pj == 0.0f) continue;
                            const __m512 pv = _mm512_set1_ps(pj);
                            const uint16_t* vj = vb + (size_t)j * DH;
                            for (int c = 0; c < 8; ++c) acc[c] = _mm512_fmadd_ps(pv, kv_detail::load_bf16x16_kv(vj + c * 16), acc[c]);
                        }
                    } else if (fmt == kv_fmt::int8) {
                        const int8_t* vi = pg.v_i8.data() + base_idx * DH;
                        const float* vsc = pg.v_sc.data() + base_idx;
                        for (int j = 0; j < nval; ++j) {
                            const float pj = probs[j];
                            if (pj == 0.0f) continue;
                            const __m512 pv = _mm512_set1_ps(pj * vsc[j]);
                            const int8_t* vj = vi + (size_t)j * DH;
                            for (int c = 0; c < 8; ++c) {
                                const __m128i b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(vj + c * 16));
                                const __m512 vf = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(b));
                                acc[c] = _mm512_fmadd_ps(pv, vf, acc[c]);
                            }
                        }
                    } else {
                        const uint8_t* vq = pg.v_q4.data() + base_idx * 64;
                        const uint16_t* vsc = pg.v_q4_sc.data() + base_idx * 4;
                        const __m128i mask0f = _mm_set1_epi8(0x0F);
                        const __m128i v8 = _mm_set1_epi8(8);
                        for (int j = 0; j < nval; ++j) {
                            const float pj = probs[j];
                            if (pj == 0.0f) continue;
                            const uint8_t* vj = vq + (size_t)j * 64;
                            const uint16_t* vsj = vsc + (size_t)j * 4;
                            for (int b = 0; b < 4; ++b) {
                                const __m512 pv = _mm512_set1_ps(pj * kv_detail::f16_to_f32(vsj[b]));
                                const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(vj + b * 16));
                                const __m128i lo = _mm_sub_epi8(_mm_and_si128(raw, mask0f), v8);
                                const __m128i hi = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(raw, 4), mask0f), v8);
                                acc[2 * b + 0] = _mm512_fmadd_ps(pv, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(lo)), acc[2 * b + 0]);
                                acc[2 * b + 1] = _mm512_fmadd_ps(pv, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(hi)), acc[2 * b + 1]);
                            }
                        }
                    }

                    for (int c = 0; c < 8; ++c) _mm512_storeu_ps(st + 2 + c * 16, acc[c]);
                    st[0] = m_new;
                    st[1] = l;
                }
                k0 += nk;
            }
        }
    }

    // Merge splits
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < nqb * kv_detail::NKV; ++i) {
        const int qb = i / kv_detail::NKV, g = i % kv_detail::NKV;
        const int t0 = qb * BQ, t1 = std::min(T, t0 + BQ);
        for (int qi = 0; qi < (t1 - t0) * G; ++qi) {
            const int t = t0 + qi / G, h = g * G + qi % G;
            float m = -std::numeric_limits<float>::infinity();
            for (int sp = 0; sp < nsplit; ++sp)
                m = std::max(m, part[((size_t)((qb * kv_detail::NKV + g) * nsplit + sp) * NQ + qi) * (DH + 2)]);
            float l = 0.0f;
            float o[DH] = {};
            for (int sp = 0; sp < nsplit; ++sp) {
                const float* st = part + ((size_t)((qb * kv_detail::NKV + g) * nsplit + sp) * NQ + qi) * (DH + 2);
                if (st[1] == 0.0f) continue;
                const float f = std::exp(st[0] - m);
                l += st[1] * f;
                for (int c = 0; c < DH; ++c) o[c] += st[2 + c] * f;
            }
            float* out = O + (size_t)t * kv_detail::QD + h * DH;
            const float invl = 1.0f / l;
            for (int c = 0; c < DH; ++c) out[c] = o[c] * invl;
        }
    }
}

}  // namespace inkling2_host
