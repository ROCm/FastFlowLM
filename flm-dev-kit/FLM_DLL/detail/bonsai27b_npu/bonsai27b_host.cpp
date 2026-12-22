// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file bonsai27b_host.cpp
/// \brief Host AVX2/AVX-512 + OpenMP kernels for Ternary Bonsai 2.5 27B.
#include "bonsai27b_host.hpp"

#include <immintrin.h>
#include <omp.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace bonsai27b {

namespace {

inline uint16_t f32_to_bf16(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    const uint32_t lsb = (u >> 16) & 1u;
    return static_cast<uint16_t>((u + 0x7FFFu + lsb) >> 16);
}

inline float bf16_to_f32(uint16_t h) {
    uint32_t u = static_cast<uint32_t>(h) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline float f16_to_f32(uint16_t h) {
#if defined(__F16C__)
    return _cvtsh_ss(h);
#else
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t u;
    if (exp == 0) {
        if (mant == 0) {
            u = sign;
        } else {
            uint32_t m = mant;
            int e = -14;
            while ((m & 0x0400u) == 0) {
                m <<= 1;
                --e;
            }
            m &= 0x03FFu;
            u = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31) {
        u = sign | 0x7F800000u | (mant << 13);
    } else {
        u = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &u, 4);
    return f;
#endif
}

inline float bf16r(float x) { return bf16_to_f32(f32_to_bf16(x)); }
inline float silu_s(float x) { return x / (1.0f + std::exp(-x)); }
inline float sigmoid_s(float x) { return 1.0f / (1.0f + std::exp(-x)); }
inline float softplus_s(float x) { return x > 0.f ? x + std::log1p(std::exp(-x)) : std::log1p(std::exp(x)); }

inline __m256 bf16r8(const float* p) {
    const __m256i u = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
    const __m256i odd = _mm256_and_si256(_mm256_srli_epi32(u, 16), _mm256_set1_epi32(1));
    const __m256i r = _mm256_add_epi32(u, _mm256_add_epi32(odd, _mm256_set1_epi32(0x7FFF)));
    return _mm256_castsi256_ps(_mm256_and_si256(r, _mm256_set1_epi32(static_cast<int>(0xFFFF0000u))));
}

inline void fwht_run(float* v, size_t n) {
    for (size_t j = 0; j < n; j += 8) {
        __m256 x = _mm256_loadu_ps(v + j);
        __m256 s = _mm256_permute_ps(x, 0xB1);
        x = _mm256_blend_ps(_mm256_add_ps(x, s), _mm256_sub_ps(s, x), 0xAA);
        s = _mm256_permute_ps(x, 0x4E);
        x = _mm256_blend_ps(_mm256_add_ps(x, s), _mm256_sub_ps(s, x), 0xCC);
        s = _mm256_permute2f128_ps(x, x, 0x01);
        x = _mm256_blend_ps(_mm256_add_ps(x, s), _mm256_sub_ps(s, x), 0xF0);
        _mm256_storeu_ps(v + j, x);
    }
    size_t h = 8;
    for (; 2 * h < n; h *= 4) {
        for (size_t i = 0; i < n; i += 4 * h) {
            for (size_t j = i; j < i + h; j += 8) {
                const __m256 a0 = _mm256_loadu_ps(v + j);
                const __m256 a1 = _mm256_loadu_ps(v + j + h);
                const __m256 a2 = _mm256_loadu_ps(v + j + 2 * h);
                const __m256 a3 = _mm256_loadu_ps(v + j + 3 * h);
                const __m256 b0 = _mm256_add_ps(a0, a1);
                const __m256 b1 = _mm256_sub_ps(a0, a1);
                const __m256 b2 = _mm256_add_ps(a2, a3);
                const __m256 b3 = _mm256_sub_ps(a2, a3);
                _mm256_storeu_ps(v + j, _mm256_add_ps(b0, b2));
                _mm256_storeu_ps(v + j + 2 * h, _mm256_sub_ps(b0, b2));
                _mm256_storeu_ps(v + j + h, _mm256_add_ps(b1, b3));
                _mm256_storeu_ps(v + j + 3 * h, _mm256_sub_ps(b1, b3));
            }
        }
    }
    if (h < n) {
        for (size_t j = 0; j < h; j += 8) {
            const __m256 a = _mm256_loadu_ps(v + j);
            const __m256 c = _mm256_loadu_ps(v + j + h);
            _mm256_storeu_ps(v + j, _mm256_add_ps(a, c));
            _mm256_storeu_ps(v + j + h, _mm256_sub_ps(a, c));
        }
    }
}

inline __m256i bfp16_mant(__m256i u, __m256i e, __m256i E) {
    const __m256i one = _mm256_set1_epi32(1);
    const __m256i normal = _mm256_cmpgt_epi32(e, _mm256_setzero_si256());
    const __m256i sig = _mm256_and_si256(
        normal, _mm256_or_si256(_mm256_and_si256(u, _mm256_set1_epi32(0x7F)), _mm256_set1_epi32(0x80)));
    const __m256i sh = _mm256_min_epi32(_mm256_add_epi32(_mm256_sub_epi32(E, e), one), _mm256_set1_epi32(9));
    __m256i q = _mm256_srlv_epi32(sig, sh);
    const __m256i rem = _mm256_and_si256(sig, _mm256_sub_epi32(_mm256_sllv_epi32(one, sh), one));
    const __m256i half = _mm256_sllv_epi32(one, _mm256_sub_epi32(sh, one));
    const __m256i up = _mm256_or_si256(
        _mm256_cmpgt_epi32(rem, half),
        _mm256_and_si256(_mm256_cmpeq_epi32(rem, half), _mm256_cmpeq_epi32(_mm256_and_si256(q, one), one)));
    q = _mm256_sub_epi32(q, up);
    const __m256i neg = _mm256_cmpgt_epi32(_mm256_and_si256(u, _mm256_set1_epi32(0x8000)), _mm256_setzero_si256());
    return _mm256_sub_epi32(_mm256_xor_si256(q, neg), neg);
}

inline void bfp16_v64(const __m256 (&r)[8], uint8_t* o) {
    const __m256i one = _mm256_set1_epi32(1);
    const __m256i ff = _mm256_set1_epi32(0xFF);
    for (int t = 0; t < 8; ++t) {
        __m256i u = _mm256_castps_si256(r[t]);
        u = _mm256_srli_epi32(
            _mm256_add_epi32(_mm256_add_epi32(u, _mm256_set1_epi32(0x7FFF)),
                             _mm256_and_si256(_mm256_srli_epi32(u, 16), one)),
            16);
        const __m256i e = _mm256_and_si256(_mm256_srli_epi32(u, 7), ff);
        __m256i E = _mm256_max_epi32(e, _mm256_permute2x128_si256(e, e, 1));
        E = _mm256_max_epi32(E, _mm256_shuffle_epi32(E, 0x4E));
        E = _mm256_max_epi32(E, _mm256_shuffle_epi32(E, 0xB1));
        __m256i q = bfp16_mant(u, e, E);
        const __m256i out = _mm256_or_si256(_mm256_cmpgt_epi32(q, _mm256_set1_epi32(127)),
                                            _mm256_cmpgt_epi32(_mm256_set1_epi32(-128), q));
        if (!_mm256_testz_si256(out, out)) {
            E = _mm256_add_epi32(E, one);
            q = bfp16_mant(u, e, E);
        }
        const __m256i p16 = _mm256_packs_epi32(q, q);
        const __m256i p8 = _mm256_packs_epi16(p16, p16);
        const uint64_t mant =
            static_cast<uint32_t>(_mm_cvtsi128_si32(_mm256_castsi256_si128(p8))) |
            (static_cast<uint64_t>(static_cast<uint32_t>(_mm_cvtsi128_si32(_mm256_extracti128_si256(p8, 1)))) << 32);
        o[9 * t] = static_cast<uint8_t>(_mm_cvtsi128_si32(_mm256_castsi256_si128(E)));
        std::memcpy(o + 9 * t + 1, &mant, 8);
    }
}

void rms_vec(const float* x, size_t d, const float* w, double eps, float* out) {
    double ss = 0.0;
    for (size_t j = 0; j < d; ++j) ss += static_cast<double>(x[j]) * x[j];
    const float r = static_cast<float>(1.0 / std::sqrt(ss / static_cast<double>(d) + eps));
    for (size_t j = 0; j < d; ++j) out[j] = x[j] * r * w[j];
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx512f")))
#endif
void silu_rows_avx512(float* x, size_t n) {
    const __m512 one = _mm512_set1_ps(1.f);
    const __m512 log2e = _mm512_set1_ps(1.44269504088896341f);
    const __m512 c1 = _mm512_set1_ps(0.693359375f);
    const __m512 c2 = _mm512_set1_ps(-2.12194440e-4f);
    const __m512 lo = _mm512_set1_ps(-87.3f);
    const __m512 hi = _mm512_set1_ps(88.3f);
    size_t j = 0;
    for (; j + 16 <= n; j += 16) {
        const __m512 v = _mm512_loadu_ps(x + j);
        __m512 a = _mm512_min_ps(_mm512_max_ps(_mm512_sub_ps(_mm512_setzero_ps(), v), lo), hi);
        const __m512 fx = _mm512_roundscale_ps(_mm512_mul_ps(a, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        a = _mm512_sub_ps(_mm512_sub_ps(a, _mm512_mul_ps(fx, c1)), _mm512_mul_ps(fx, c2));
        __m512 y = _mm512_set1_ps(1.9875691500e-4f);
        y = _mm512_fmadd_ps(y, a, _mm512_set1_ps(1.3981999507e-3f));
        y = _mm512_fmadd_ps(y, a, _mm512_set1_ps(8.3334519073e-3f));
        y = _mm512_fmadd_ps(y, a, _mm512_set1_ps(4.1665795894e-2f));
        y = _mm512_fmadd_ps(y, a, _mm512_set1_ps(1.6666665459e-1f));
        y = _mm512_fmadd_ps(y, a, _mm512_set1_ps(5.0000001201e-1f));
        y = _mm512_fmadd_ps(y, _mm512_mul_ps(a, a), _mm512_add_ps(a, one));
        const __m512 e = _mm512_scalef_ps(y, fx);
        _mm512_storeu_ps(x + j, _mm512_div_ps(v, _mm512_add_ps(one, e)));
    }
    for (; j < n; ++j) x[j] = silu_s(x[j]);
}

bool have_avx512f() {
#if defined(__GNUC__) || defined(__clang__)
    static const bool ok = __builtin_cpu_supports("avx512f");
    return ok;
#else
    return false;
#endif
}

void silu_rows(float* x, size_t n) {
    if (have_avx512f()) {
        silu_rows_avx512(x, n);
        return;
    }
    for (size_t j = 0; j < n; ++j) x[j] = silu_s(x[j]);
}

#if defined(__GNUC__) || defined(__clang__)
#pragma GCC push_options
#pragma GCC optimize("fp-contract=off")
__attribute__((target("avx512f")))
#endif
void delta_head_avx512(size_t dim, size_t R, float* Sh,
                       const float* K, size_t kstride,
                       const float* Q, size_t qstride,
                       const float* V, size_t vstride,
                       const float* dcs, const float* bts, size_t gstride,
                       const float* nw, const float* Z, size_t zstride,
                       float* og_head, size_t ogstride, double eps) {
    alignas(64) float tv[128], tvn[128], delta[128], o[128], on[128];
    const float inv_sqrt = 1.0f / std::sqrt(static_cast<float>(dim));
    std::memset(tv, 0, sizeof(tv));
    {
        const __m512 dc = _mm512_set1_ps(dcs[0]);
        for (size_t i = 0; i < dim; ++i) {
            const float* Si = Sh + i * dim;
            const __m512 ki = _mm512_set1_ps(K[i]);
            for (size_t j = 0; j < dim; j += 16) {
                _mm512_storeu_ps(
                    tv + j,
                    _mm512_add_ps(_mm512_loadu_ps(tv + j),
                                  _mm512_mul_ps(ki, _mm512_mul_ps(_mm512_loadu_ps(Si + j), dc))));
            }
        }
    }
    for (size_t t = 0; t < R; ++t) {
        const float* k = K + t * kstride;
        const float* q = Q + t * qstride;
        const float* v = V + t * vstride;
        const float bt = bts[t * gstride];
        for (size_t j = 0; j < dim; ++j) delta[j] = bt * (v[j] - tv[j]);
        std::memset(o, 0, sizeof(o));
        const bool next = (t + 1 < R);
        const float* kn = next ? K + (t + 1) * kstride : nullptr;
        if (next) std::memset(tvn, 0, sizeof(tvn));
        const __m512 dc = _mm512_set1_ps(dcs[t * gstride]);
        const __m512 dcn = _mm512_set1_ps(next ? dcs[(t + 1) * gstride] : 0.f);
        for (size_t i = 0; i < dim; ++i) {
            float* Si = Sh + i * dim;
            const __m512 ki = _mm512_set1_ps(k[i]);
            const __m512 qi = _mm512_set1_ps(q[i]);
            const __m512 kni = _mm512_set1_ps(next ? kn[i] : 0.f);
            for (size_t j = 0; j < dim; j += 16) {
                const __m512 sv = _mm512_add_ps(_mm512_mul_ps(_mm512_loadu_ps(Si + j), dc),
                                                _mm512_mul_ps(ki, _mm512_loadu_ps(delta + j)));
                _mm512_storeu_ps(Si + j, sv);
                _mm512_storeu_ps(o + j, _mm512_add_ps(_mm512_loadu_ps(o + j), _mm512_mul_ps(sv, qi)));
                if (next) {
                    _mm512_storeu_ps(
                        tvn + j,
                        _mm512_add_ps(_mm512_loadu_ps(tvn + j),
                                      _mm512_mul_ps(kni, _mm512_mul_ps(sv, dcn))));
                }
            }
        }
        for (size_t j = 0; j < dim; ++j) o[j] *= inv_sqrt;
        rms_vec(o, dim, nw, eps, on);
        float* out = og_head + t * ogstride;
        const float* zz = Z + t * zstride;
        for (size_t j = 0; j < dim; ++j) out[j] = on[j] * silu_s(zz[j]);
        if (next) std::memcpy(tv, tvn, sizeof(tv));
    }
}
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC pop_options
#endif

void delta_head_scalar(size_t dim, size_t R, float* Sh,
                       const float* K, size_t kstride,
                       const float* Q, size_t qstride,
                       const float* V, size_t vstride,
                       const float* dcs, const float* bts, size_t gstride,
                       const float* nw, const float* Z, size_t zstride,
                       float* og_head, size_t ogstride, double eps) {
    float tv[128], delta[128], o[128], on[128];
    const float inv_sqrt = 1.0f / std::sqrt(static_cast<float>(dim));
    for (size_t t = 0; t < R; ++t) {
        const float* k = K + t * kstride;
        const float* q = Q + t * qstride;
        const float* v = V + t * vstride;
        const float dc = dcs[t * gstride];
        const float bt = bts[t * gstride];
        std::memset(tv, 0, sizeof(tv));
        for (size_t i = 0; i < dim; ++i) {
            const float* Si = Sh + i * dim;
            const float ki = k[i];
            for (size_t j = 0; j < dim; ++j) tv[j] += ki * (Si[j] * dc);
        }
        for (size_t j = 0; j < dim; ++j) delta[j] = bt * (v[j] - tv[j]);
        std::memset(o, 0, sizeof(o));
        for (size_t i = 0; i < dim; ++i) {
            float* Si = Sh + i * dim;
            const float ki = k[i];
            const float qi = q[i];
            for (size_t j = 0; j < dim; ++j) {
                const float s = Si[j] * dc + ki * delta[j];
                Si[j] = s;
                o[j] += s * qi;
            }
        }
        for (size_t j = 0; j < dim; ++j) o[j] *= inv_sqrt;
        rms_vec(o, dim, nw, eps, on);
        float* out = og_head + t * ogstride;
        const float* zz = Z + t * zstride;
        for (size_t j = 0; j < dim; ++j) out[j] = on[j] * silu_s(zz[j]);
    }
}

template <class Load>
void hadamard_tile_bfp_impl(size_t T, size_t K, uint8_t* outb, const Load& load) {
    constexpr size_t MAC = 8;
    constexpr size_t TN = 32;
    constexpr size_t TK = 128;
    constexpr size_t BLK = kHadBlock;  // 1024
    constexpr size_t SUB = TN / MAC;   // 4
    constexpr size_t LD = BLK + 16;
    constexpr size_t TB = TK * TN * 9 / 8;  // 4608 B
    const size_t NB = T / TN;
    const size_t KBLK = K / BLK;
    const __m256 scale = _mm256_set1_ps(1.0f / 32.0f);  // 1/sqrt(1024)
#pragma omp parallel
    {
        std::vector<float> buf(MAC * LD);
#pragma omp for schedule(dynamic, 2)
        for (long long task = 0; task < static_cast<long long>(NB * SUB * KBLK); ++task) {
            const size_t nb = static_cast<size_t>(task) / (SUB * KBLK);
            const size_t rem = static_cast<size_t>(task) % (SUB * KBLK);
            const size_t ti = rem / KBLK;
            const size_t b0 = (rem % KBLK) * BLK;
            for (size_t r = 0; r < MAC; ++r) {
                float* v = buf.data() + r * LD;
                load(nb * TN + ti * MAC + r, b0, v);
                fwht_run(v, BLK);
            }
            const float* b = buf.data();
            for (size_t kl = 0; kl < BLK / TK; ++kl) {
                uint8_t* w = outb + ((b0 / TK + kl) * NB + nb) * TB;
                for (size_t si = 0; si < TK / MAC; ++si) {
                    const size_t c = kl * TK + si * MAC;
                    const __m256 rr[8] = {
                        _mm256_mul_ps(_mm256_loadu_ps(b + 0 * LD + c), scale),
                        _mm256_mul_ps(_mm256_loadu_ps(b + 1 * LD + c), scale),
                        _mm256_mul_ps(_mm256_loadu_ps(b + 2 * LD + c), scale),
                        _mm256_mul_ps(_mm256_loadu_ps(b + 3 * LD + c), scale),
                        _mm256_mul_ps(_mm256_loadu_ps(b + 4 * LD + c), scale),
                        _mm256_mul_ps(_mm256_loadu_ps(b + 5 * LD + c), scale),
                        _mm256_mul_ps(_mm256_loadu_ps(b + 6 * LD + c), scale),
                        _mm256_mul_ps(_mm256_loadu_ps(b + 7 * LD + c), scale),
                    };
                    bfp16_v64(rr, w + ((ti / 2) * 2 * (TK / MAC) + 2 * si + (ti % 2)) * 72);
                }
            }
        }
    }
}

}  // namespace

void embed_pq2_row(const uint8_t* pq2_row, const float* hidden_signs, float* out_f32) {
    // 40 PQ2_0 blocks of 128 values (34 B each: fp16 scale + 32 B of 2-bit codes {0,1,2} -> {-1,0,+1})
    for (size_t b = 0; b < kHidden / 128; ++b) {
        const uint8_t* blk = pq2_row + b * 34;
        uint16_t sh;
        std::memcpy(&sh, blk, 2);
        const float sc = f16_to_f32(sh);
        float* dst = out_f32 + b * 128;
        for (size_t j = 0; j < 32; ++j) {
            const uint8_t byte = blk[2 + j];
            dst[4 * j + 0] = static_cast<float>(static_cast<int>((byte >> 0) & 3u) - 1) * sc;
            dst[4 * j + 1] = static_cast<float>(static_cast<int>((byte >> 2) & 3u) - 1) * sc;
            dst[4 * j + 2] = static_cast<float>(static_cast<int>((byte >> 4) & 3u) - 1) * sc;
            dst[4 * j + 3] = static_cast<float>(static_cast<int>((byte >> 6) & 3u) - 1) * sc;
        }
    }
    // Un-rotate: hidden_signs * H_1024(x) / 32
    for (size_t b0 = 0; b0 < kHidden; b0 += kHadBlock) {
        fwht_run(out_f32 + b0, kHadBlock);
    }
    constexpr float inv32 = 1.0f / 32.0f;
    for (size_t i = 0; i < kHidden; ++i) {
        out_f32[i] *= hidden_signs[i] * inv32;
    }
}

void rmsnorm_rows(const float* x, size_t T, size_t d, const float* w, double eps, float* out) {
#pragma omp parallel for
    for (long long t = 0; t < static_cast<long long>(T); ++t) {
        rms_vec(x + static_cast<size_t>(t) * d, d, w, eps, out + static_cast<size_t>(t) * d);
    }
}

void split_rows(const float* y, size_t T, size_t N, const SplitPart* parts, size_t n_parts) {
#pragma omp parallel for
    for (long long t = 0; t < static_cast<long long>(T); ++t) {
        for (size_t i = 0; i < n_parts; ++i) {
            const SplitPart& q = parts[i];
            std::memcpy(q.dst + static_cast<size_t>(t) * q.width,
                        y + static_cast<size_t>(t) * N + q.off, q.width * sizeof(float));
        }
    }
}

void hadamard_tile_x_bfp(const float* x, size_t T, size_t K, const float* signs, uint8_t* out) {
    hadamard_tile_bfp_impl(T, K, out, [&](size_t row, size_t b0, float* v) {
        const float* src = x + row * K + b0;
        if (signs) {
            const float* sg = signs + b0;
            for (size_t j = 0; j < kHadBlock; j += 8) {
                _mm256_storeu_ps(v + j, _mm256_mul_ps(_mm256_loadu_ps(src + j), _mm256_loadu_ps(sg + j)));
            }
        } else {
            std::memcpy(v, src, kHadBlock * sizeof(float));
        }
    });
}

void hadamard_tile_swiglu_bfp(const float* ug, size_t T, size_t ff, size_t ld, uint8_t* out) {
    hadamard_tile_bfp_impl(T, ff, out, [&](size_t row, size_t b0, float* v) {
        const float* u = ug + row * ld + b0;
        const float* g = u + ff;
        for (size_t j = 0; j < kHadBlock; ++j) {
            v[j] = (g[j] / (1.0f + std::exp(-g[j]))) * u[j];
        }
    });
}

void deltanet_block(size_t T, size_t t_real,
                    const float* qkv, const float* z, const float* ab, size_t ab_ld,
                    const float* convw, const float* ssm_a, const float* dt_bias, const float* ssm_nw,
                    uint16_t* conv_state_bf16, float* s_state_f32, float* og_out) {
    constexpr size_t kDim = 128;
    constexpr size_t kKeyHeads = 16;
    constexpr size_t kValHeads = 48;
    constexpr size_t kKeyW = kKeyHeads * kDim;    // 2048
    constexpr size_t kValW = kValHeads * kDim;    // 6144
    constexpr size_t kNch = 2 * kKeyW + kValW;    // 10240
    constexpr size_t kTaps = 4;
    constexpr size_t kPre = kTaps - 1;            // 3
    constexpr size_t kAbPlanes = 8;
    constexpr size_t kAbLanes = 48;
    constexpr double kEps = 1e-6;

    std::memset(og_out, 0, T * kValW * sizeof(float));
    if (t_real == 0) return;

    std::vector<float> carry(kPre * kNch);
    for (size_t i = 0; i < kPre * kNch; ++i) carry[i] = bf16_to_f32(conv_state_bf16[i]);

    std::vector<float> Q(t_real * kKeyW);
    std::vector<float> Kk(t_real * kKeyW);
    std::vector<float> V(t_real * kValW);
    std::vector<float> decay(t_real * kValHeads);
    std::vector<float> beta(t_real * kValHeads);

#pragma omp parallel
    {
        std::vector<float> c(kNch);
#pragma omp for
        for (long long tt = 0; tt < static_cast<long long>(t_real); ++tt) {
            const size_t t = static_cast<size_t>(tt);
            std::fill(c.begin(), c.end(), 0.f);
            for (size_t r = 0; r < kTaps; ++r) {
                const long long s = tt - static_cast<long long>(kPre) + static_cast<long long>(r);
                const float* __restrict cw = convw + r * kNch;
                if (s < 0) {
                    const float* __restrict v = carry.data() + (static_cast<size_t>(s) + kPre) * kNch;
                    for (size_t j = 0; j < kNch; ++j) c[j] += cw[j] * v[j];
                } else {
                    const float* __restrict v = qkv + static_cast<size_t>(s) * kNch;
                    size_t j = 0;
                    for (; j + 8 <= kNch; j += 8) {
                        _mm256_storeu_ps(
                            c.data() + j,
                            _mm256_add_ps(_mm256_loadu_ps(c.data() + j),
                                          _mm256_mul_ps(_mm256_loadu_ps(cw + j), bf16r8(v + j))));
                    }
                    for (; j < kNch; ++j) c[j] += cw[j] * bf16r(v[j]);
                }
            }
            silu_rows(c.data(), kNch);
            for (size_t hh = 0; hh < kKeyHeads; ++hh) {
                for (int which = 0; which < 2; ++which) {
                    const float* src = c.data() + which * kKeyW + hh * kDim;
                    float* dst = (which ? Kk : Q).data() + t * kKeyW + hh * kDim;
                    double ss = 0.0;
                    for (size_t j = 0; j < kDim; ++j) ss += static_cast<double>(src[j]) * src[j];
                    const float r = static_cast<float>(1.0 / std::sqrt(ss + kEps));
                    for (size_t j = 0; j < kDim; ++j) dst[j] = src[j] * r;
                }
            }
            std::memcpy(V.data() + t * kValW, c.data() + 2 * kKeyW, kValW * sizeof(float));

            // Sum 8 planes of [48 alpha | 48 beta] from qkvz_ab GEMM output
            const float* y = ab + t * ab_ld;
            for (size_t h = 0; h < kValHeads; ++h) {
                float a = 0.f, b = 0.f;
                for (size_t p = 0; p < kAbPlanes; ++p) {
                    a += y[p * 2 * kAbLanes + h];
                    b += y[p * 2 * kAbLanes + kAbLanes + h];
                }
                decay[t * kValHeads + h] = std::exp(ssm_a[h] * softplus_s(a + dt_bias[h]));
                beta[t * kValHeads + h] = sigmoid_s(b);
            }
        }
    }

    // Update conv_state tail
    for (size_t r = 0; r < kPre; ++r) {
        const long long s = static_cast<long long>(t_real) - static_cast<long long>(kPre) + static_cast<long long>(r);
        if (s < 0) {
            std::memcpy(conv_state_bf16 + r * kNch, conv_state_bf16 + (t_real + r) * kNch, kNch * sizeof(uint16_t));
        } else {
            const float* row = qkv + static_cast<size_t>(s) * kNch;
            for (size_t j = 0; j < kNch; ++j) conv_state_bf16[r * kNch + j] = f32_to_bf16(row[j]);
        }
    }

    // Phase 2: per-head gated delta rule (48 value heads, grouped 3:1 to 16 key heads)
    const bool use_avx512 = have_avx512f();
#pragma omp parallel for
    for (long long h = 0; h < static_cast<long long>(kValHeads); ++h) {
        const size_t vh = static_cast<size_t>(h);
        const size_t kh = vh / 3;
        float* Sh = s_state_f32 + vh * (kDim * kDim);
        if (use_avx512) {
            delta_head_avx512(kDim, t_real, Sh,
                              Kk.data() + kh * kDim, kKeyW,
                              Q.data() + kh * kDim, kKeyW,
                              V.data() + vh * kDim, kValW,
                              decay.data() + vh, beta.data() + vh, kValHeads,
                              ssm_nw, z + vh * kDim, kValW,
                              og_out + vh * kDim, kValW, kEps);
        } else {
            delta_head_scalar(kDim, t_real, Sh,
                              Kk.data() + kh * kDim, kKeyW,
                              Q.data() + kh * kDim, kKeyW,
                              V.data() + vh * kDim, kValW,
                              decay.data() + vh, beta.data() + vh, kValHeads,
                              ssm_nw, z + vh * kDim, kValW,
                              og_out + vh * kDim, kValW, kEps);
        }
    }
}

void attention_prep(size_t T, size_t t_real, size_t pos0,
                    const float* q, const float* k, const float* v,
                    const float* qn, const float* kn, const double* inv_freq,
                    uint16_t* kv_bf16, float* Q_out) {
    constexpr size_t kNh = 24;
    constexpr size_t kKvh = 4;
    constexpr size_t kHd = 256;
    constexpr size_t kRotHalf = 32;
    constexpr size_t kQw = kNh * kHd;    // 6144
    constexpr size_t kKvw = kKvh * kHd;  // 1024
    constexpr size_t kKvRowElems = 2 * kKvw;  // 2048 bf16 = 4096 B
    constexpr float kScale = 1.0f / 16.0f;    // 1 / sqrt(256)
    constexpr double kEps = 1e-6;

    std::memset(Q_out, 0, T * kQw * sizeof(float));
#pragma omp parallel
    {
        float kh[kKvw], cs[kRotHalf], sn[kRotHalf];
#pragma omp for
        for (long long tt = 0; tt < static_cast<long long>(t_real); ++tt) {
            const size_t t = static_cast<size_t>(tt);
            const size_t p = pos0 + t;
            for (size_t i = 0; i < kRotHalf; ++i) {
                const double a = static_cast<double>(p) * inv_freq[i];
                cs[i] = static_cast<float>(std::cos(a));
                sn[i] = static_cast<float>(std::sin(a));
            }
            for (size_t h = 0; h < kNh; ++h) {
                float* dst = Q_out + t * kQw + h * kHd;
                rms_vec(q + t * kQw + h * kHd, kHd, qn, kEps, dst);
                for (size_t i = 0; i < kRotHalf; ++i) {
                    const float x1 = dst[i], x2 = dst[kRotHalf + i];
                    dst[i] = x1 * cs[i] - x2 * sn[i];
                    dst[kRotHalf + i] = x2 * cs[i] + x1 * sn[i];
                }
                for (size_t j = 0; j < kHd; ++j) dst[j] *= kScale;
            }
            for (size_t h = 0; h < kKvh; ++h) {
                float* kd = kh + h * kHd;
                rms_vec(k + t * kKvw + h * kHd, kHd, kn, kEps, kd);
                for (size_t i = 0; i < kRotHalf; ++i) {
                    const float x1 = kd[i], x2 = kd[kRotHalf + i];
                    kd[i] = x1 * cs[i] - x2 * sn[i];
                    kd[kRotHalf + i] = x2 * cs[i] + x1 * sn[i];
                }
            }
            uint16_t* kv_row = kv_bf16 + p * kKvRowElems;
            const float* vr = v + t * kKvw;
            for (size_t j = 0; j < kKvw; ++j) {
                kv_row[j] = f32_to_bf16(kh[j]);
                kv_row[kKvw + j] = f32_to_bf16(vr[j]);
            }
        }
    }
}

void pack_fa256_q(const float* Q, size_t pos0, uint16_t* fa_q_out) {
    constexpr size_t kNh = 24;
    constexpr size_t kHd = 256;
    constexpr size_t kT = 256;
    constexpr size_t kQw = kNh * kHd;
    constexpr size_t kQHeadElems = (64 + kT) * kHd;  // 81920 bf16
    constexpr float kLog2e = 1.4426950408889634f;
    const int32_t rec = static_cast<int32_t>(pos0);

    for (size_t h = 0; h < kNh; ++h) {
        std::memset(fa_q_out + h * kQHeadElems, 0, 64 * kHd * sizeof(uint16_t));
        std::memcpy(fa_q_out + h * kQHeadElems, &rec, sizeof(rec));
    }
#pragma omp parallel for
    for (long long ht = 0; ht < static_cast<long long>(kNh * kT); ++ht) {
        const size_t h = static_cast<size_t>(ht) / kT;
        const size_t t = static_cast<size_t>(ht) % kT;
        uint16_t* dst = fa_q_out + h * kQHeadElems + (64 + t) * kHd;
        const float* src = Q + t * kQw + h * kHd;
        for (size_t j = 0; j < kHd; ++j) dst[j] = f32_to_bf16(src[j] * kLog2e);
    }
}

void apply_attn_gate(const float* o, const float* gate, size_t T, size_t t_real, float* og_out) {
    constexpr size_t kQw = 24 * 256;  // 6144
    if (t_real < T) {
        std::memset(og_out + t_real * kQw, 0, (T - t_real) * kQw * sizeof(float));
    }
#pragma omp parallel for
    for (long long tt = 0; tt < static_cast<long long>(t_real); ++tt) {
        const size_t base = static_cast<size_t>(tt) * kQw;
        for (size_t j = 0; j < kQw; ++j) {
            og_out[base + j] = o[base + j] * sigmoid_s(gate[base + j]);
        }
    }
}

void f32_to_bf16_vec(const float* src, uint16_t* dst, size_t n) {
    for (size_t i = 0; i < n; ++i) dst[i] = f32_to_bf16(src[i]);
}

}  // namespace bonsai27b
