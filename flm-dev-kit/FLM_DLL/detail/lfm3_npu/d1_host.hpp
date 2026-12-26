// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#pragma once
/// \file d1_host.hpp
/// \brief host helpers of the d1 prompt passes (d1_npu.cpp, d1_lfm2.cpp): AVX-512 bf16 rows, norms, the stage
///        profile (D1_PROFILE=1) and the weight loaders
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include "lfm3_model_def.hpp"
#include "d1_acc16.hpp"

namespace d1_host {

using namespace lfm3_cpu;

// ---- AVX-512 row helpers ----
inline __m512 ld_bf(const uint16_t* p) {
    return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)p)), 16));
}
/// 16 floats -> bf16, round to nearest even
inline void st_bf(uint16_t* p, __m512 v) {
    __m512i u = _mm512_castps_si512(v);
    const __m512i lsb = _mm512_and_si512(_mm512_srli_epi32(u, 16), _mm512_set1_epi32(1));
    u = _mm512_add_epi32(u, _mm512_add_epi32(_mm512_set1_epi32(0x7FFF), lsb));
    _mm256_storeu_si256((__m256i*)p, _mm512_cvtepi32_epi16(_mm512_srli_epi32(u, 16)));
}
inline float sum_sq_f32(const float* x, int n) {
    __m512 s = _mm512_setzero_ps();
    for (int i = 0; i < n; i += 16) { const __m512 v = _mm512_loadu_ps(x + i); s = _mm512_fmadd_ps(v, v, s); }
    return _mm512_reduce_add_ps(s);
}
inline float sum_sq_bf(const uint16_t* x, int n) {
    __m512 s = _mm512_setzero_ps();
    for (int i = 0; i < n; i += 16) { const __m512 v = ld_bf(x + i); s = _mm512_fmadd_ps(v, v, s); }
    return _mm512_reduce_add_ps(s);
}
/// y = bf16(w * x * rsqrt(mean(x^2) + eps)), x fp32
inline void norm_f32_to_bf(uint16_t* y, const float* x, const float* w, int n, float eps) {
    const __m512 r = _mm512_set1_ps(1.0f / std::sqrt(sum_sq_f32(x, n) / (float)n + eps));
    for (int i = 0; i < n; i += 16)
        st_bf(y + i, _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(x + i), r), _mm512_loadu_ps(w + i)));
}
/// x += w * y * rsqrt(mean(y^2) + eps), y bf16
inline void add_norm_bf(float* x, const uint16_t* y, const float* w, int n, float eps) {
    const __m512 r = _mm512_set1_ps(1.0f / std::sqrt(sum_sq_bf(y, n) / (float)n + eps));
    for (int i = 0; i < n; i += 16)
        _mm512_storeu_ps(x + i, _mm512_fmadd_ps(_mm512_mul_ps(ld_bf(y + i), r), _mm512_loadu_ps(w + i), _mm512_loadu_ps(x + i)));
}
inline float dot_bf_f32(const uint16_t* a, const float* w, int n) {
    __m512 s = _mm512_setzero_ps();
    for (int i = 0; i < n; i += 16) s = _mm512_fmadd_ps(ld_bf(a + i), _mm512_loadu_ps(w + i), s);
    return _mm512_reduce_add_ps(s);
}
/// one head of 128: rmsnorm (weight w) then RoPE on pairs (i, i + 64) with cos / sin [64], bf16 out
inline void norm_rope_head(uint16_t* y, const uint16_t* x, const float* w, const float* cs, const float* sn, float eps) {
    const __m512 r = _mm512_set1_ps(1.0f / std::sqrt(sum_sq_bf(x, 128) / 128.0f + eps));
    for (int i = 0; i < 64; i += 16) {
        const __m512 a = _mm512_mul_ps(_mm512_mul_ps(ld_bf(x + i), r), _mm512_loadu_ps(w + i));
        const __m512 b = _mm512_mul_ps(_mm512_mul_ps(ld_bf(x + 64 + i), r), _mm512_loadu_ps(w + 64 + i));
        const __m512 c = _mm512_loadu_ps(cs + i), s = _mm512_loadu_ps(sn + i);
        st_bf(y + i, _mm512_fnmadd_ps(b, s, _mm512_mul_ps(a, c)));
        st_bf(y + 64 + i, _mm512_fmadd_ps(a, s, _mm512_mul_ps(b, c)));
    }
}

struct stage_timer {
    bool on = std::getenv("D1_PROFILE") != nullptr;
    std::vector<std::pair<std::string, double>> acc;
    std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
    void start() { acc.clear(); t0 = std::chrono::steady_clock::now(); }
    void tick(const char* name) {
        if (!on) return;
        const auto now = std::chrono::steady_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(now - t0).count();
        t0 = now;
        for (auto& a : acc) if (a.first == name) { a.second += ms; return; }
        acc.emplace_back(name, ms);
    }
    void print(int rows, int tokens) {
        if (!on) return;
        double tot = 0;
        for (auto& a : acc) tot += a.second;
        std::fprintf(stderr, "d1 profile (%d tokens, %d rows, %.1f ms):", tokens, rows, tot);
        for (auto& a : acc) std::fprintf(stderr, "  %s %.2f", a.first.c_str(), a.second);
        std::fprintf(stderr, "\n");
    }
};

inline void load_bf16(SafeTensors& st, buffer<bf16>& b, const std::string& name, size_t n) {
    if (!st.has_tensor(name)) throw std::runtime_error("d1_npu: missing tensor " + name);
    st.load_weights(b, name);
    if (b.size() != n)
        throw std::runtime_error("d1_npu: tensor " + name + " has " + std::to_string(b.size()) + " elements, expected " + std::to_string(n));
}

/// a matmul weight into a new BO of w16_bytes(Din, Dout): the package's pre-packed bfp16 tiles <key> (U8, from a
/// converter run with --weights bfp16) as they are, else fill(dst) packs the BF16 weights here
template <typename F>
void load_w16(SafeTensors& st, npu_app& bo_maker, buffer<uint8_t>& dst, uint32_t Din, uint32_t Dout,
              const std::string& key, F&& fill) {
    const size_t n = d1_acc16::w16_bytes(Din, Dout);
    dst = bo_maker.create_bo_buffer<uint8_t>(n);
    if (st.has_tensor(key)) {
        const tensor_metadata m = st.get_tensor_metadata(key);
        if (m.dtype != "U8" || m.byte_size != n)
            throw std::runtime_error("d1_npu: tensor " + key + " is " + m.dtype + " of " + std::to_string(m.byte_size) +
                                     " bytes, expected U8 of " + std::to_string(n));
        st.load_weights(dst, key);
    } else {
        fill(dst);
    }
    dst.sync_to_device();
}

/// SHARE_W16 variant of load_w16: repacks pre-packed TEXT_W16 `.w16` tiles in RAM when present (d1:2b),
/// else calls fill(dst) to pack BF16 weights directly into SHARE_W16 tiles (d1-omni:2b).
template <typename F>
void load_w16_share(SafeTensors& st, npu_app& bo_maker, buffer<uint8_t>& dst, uint32_t Din, uint32_t Dout,
                    const std::string& key, bool is_glu, F&& fill) {
    const size_t n_share = d1_acc16::w16_share_bytes(Din, Dout);
    dst = bo_maker.create_bo_buffer<uint8_t>(n_share);
    if (st.has_tensor(key)) {
        const size_t n_old = d1_acc16::w16_bytes(Din, Dout);
        const tensor_metadata m = st.get_tensor_metadata(key);
        if (m.dtype != "U8" || m.byte_size != n_old)
            throw std::runtime_error("d1_npu: tensor " + key + " is " + m.dtype + " of " + std::to_string(m.byte_size) +
                                     " bytes, expected U8 of " + std::to_string(n_old));
        buffer<uint8_t> tmp(n_old);
        st.load_weights(tmp, key);
        d1_acc16::repack_w16_to_share(dst.data(), tmp.data(), Din, Dout, is_glu);
    } else {
        fill(dst);
    }
    dst.sync_to_device();
}

/// SHARE_Q4_0 variant of load_w16: packs `.w16` (d1:2b) or BF16 weights (d1-omni:2b) into SHARE_Q4_0 in RAM.
template <typename F>
void load_q4_0(SafeTensors& st, npu_app& bo_maker, buffer<uint8_t>& dst, uint32_t Din, uint32_t Dout,
               const std::string& key, bool is_glu, F&& fill) {
    const size_t n_q4 = d1_acc16::q4_0_bytes(Din, Dout);
    dst = bo_maker.create_bo_buffer<uint8_t>(n_q4);
    if (st.has_tensor(key)) {
        const size_t n_old = d1_acc16::w16_bytes(Din, Dout);
        const tensor_metadata m = st.get_tensor_metadata(key);
        if (m.dtype != "U8" || m.byte_size != n_old)
            throw std::runtime_error("d1_npu: tensor " + key + " is " + m.dtype + " of " + std::to_string(m.byte_size) +
                                     " bytes, expected U8 of " + std::to_string(n_old));
        buffer<uint8_t> tmp(n_old);
        st.load_weights(tmp, key);
        d1_acc16::repack_w16_to_q4_0(dst.data(), tmp.data(), Din, Dout, is_glu);
    } else {
        fill(dst);
    }
    dst.sync_to_device();
}

inline std::vector<float> to_f32(const buffer<bf16>& b) {
    std::vector<float> v(b.size());
    const uint16_t* p = u16p(b.data());
    for (size_t i = 0; i < v.size(); i++) v[i] = bf2f(p[i]);
    return v;
}


}  // namespace d1_host
