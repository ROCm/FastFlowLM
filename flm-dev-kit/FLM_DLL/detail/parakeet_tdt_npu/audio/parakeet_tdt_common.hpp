// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file parakeet_tdt_common.hpp
/// \brief Host helpers of the Parakeet-TDT engine: the thread count, bf16 <-> fp32, the safetensors reader (BF16 and F32
///        tensors, mapped in place) and the AVX-512 exp / sigmoid / tanh.
#pragma once
#include <immintrin.h>
#include <omp.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "nlohmann/json.hpp"
#include "parakeet_tdt_file_map.hpp"

namespace parakeet_tdt_cpu {

/// threads of the host kernels: PARAKEET_THREADS, else one per core (half the logical CPUs from 8 up)
inline int threads() {
    static const int n = [] {
        if (const char* e = std::getenv("PARAKEET_THREADS")) {
            const int v = std::atoi(e);
            if (v > 0) return v;
        }
        const int procs = omp_get_num_procs();
        return procs >= 8 ? procs / 2 : procs;
    }();
    return n;
}

inline float bf2f(uint16_t b) {
    const uint32_t u = (uint32_t)b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

/// round to the nearest even bf16
inline uint16_t f2bf(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

struct st_tensor {
    std::vector<int64_t> shape;
    bool bf16 = false;
    const void* data = nullptr;
    size_t numel() const {
        size_t n = 1;
        for (auto d : shape) n *= (size_t)d;
        return n;
    }
    const uint16_t* bits() const {
        if (!bf16) throw std::runtime_error("parakeet_tdt: tensor is not BF16");
        return (const uint16_t*)data;
    }
};

/// the BF16 and F32 tensors of a .safetensors file, mapped in place (others, such as BatchNorm's num_batches_tracked, skipped)
struct safetensors_file {
    file_map file;
    std::unordered_map<std::string, st_tensor> tensors;

    explicit safetensors_file(const std::string& path) : file(path) {
        const char* map = (const char*)file.data();
        uint64_t n;
        std::memcpy(&n, map, 8);
        const auto hdr = nlohmann::json::parse(std::string(map + 8, n));
        const char* base = map + 8 + n;
        for (auto it = hdr.begin(); it != hdr.end(); ++it) {
            if (it.key() == "__metadata__") continue;
            const std::string dtype = it.value()["dtype"];
            if (dtype != "BF16" && dtype != "F32") continue;
            st_tensor t;
            t.shape = it.value()["shape"].get<std::vector<int64_t>>();
            t.bf16 = dtype == "BF16";
            const auto off = it.value()["data_offsets"].get<std::vector<size_t>>();
            t.data = base + off[0];
            tensors[it.key()] = t;
        }
    }
    const st_tensor& get(const std::string& name) const {
        auto it = tensors.find(name);
        if (it == tensors.end()) throw std::runtime_error("parakeet_tdt: missing tensor " + name);
        return it->second;
    }
    /// the tensor as fp32 (bf16 widened exactly)
    std::vector<float> f32(const std::string& name) const {
        const st_tensor& t = get(name);
        std::vector<float> v(t.numel());
        if (t.bf16) {
            const uint16_t* p = (const uint16_t*)t.data;
            for (size_t i = 0; i < v.size(); i++) v[i] = bf2f(p[i]);
        } else {
            std::memcpy(v.data(), t.data, v.size() * 4);
        }
        return v;
    }
};

namespace simd {

/// 16 bf16 bit patterns -> fp32
inline __m512 load_bf16(const uint16_t* p) {
    return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)p)), 16));
}

/// e^x for x in [-87, 88] (clamped outside), within 2 ulp of std::exp
inline __m512 exp(__m512 x) {
    x = _mm512_min_ps(_mm512_max_ps(x, _mm512_set1_ps(-87.f)), _mm512_set1_ps(88.f));
    const __m512 n = _mm512_roundscale_ps(_mm512_mul_ps(x, _mm512_set1_ps(1.44269504088896341f)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512 r = _mm512_fnmadd_ps(n, _mm512_set1_ps(0.693359375f), x);
    r = _mm512_fnmadd_ps(n, _mm512_set1_ps(-2.12194440e-4f), r);
    __m512 p = _mm512_fmadd_ps(r, _mm512_set1_ps(1.9875691500e-4f), _mm512_set1_ps(1.3981999507e-3f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(8.3334519073e-3f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(4.1665795894e-2f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.6666665459e-1f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(5.0000001201e-1f));
    p = _mm512_fmadd_ps(p, _mm512_mul_ps(r, r), _mm512_add_ps(r, _mm512_set1_ps(1.f)));
    return _mm512_scalef_ps(p, n);
}

inline __m512 sigmoid(__m512 x) {
    const __m512 one = _mm512_set1_ps(1.f);
    return _mm512_div_ps(one, _mm512_add_ps(one, exp(_mm512_sub_ps(_mm512_setzero_ps(), x))));
}

inline __m512 silu(__m512 x) { return _mm512_mul_ps(x, sigmoid(x)); }

/// tanh x = sign(x) (1 - e) / (1 + e) with e = exp(-2 |x|)
inline __m512 tanh(__m512 x) {
    const __m512 ax = _mm512_abs_ps(x);
    const __m512 e = exp(_mm512_mul_ps(ax, _mm512_set1_ps(-2.f)));
    const __m512 one = _mm512_set1_ps(1.f);
    const __m512 t = _mm512_div_ps(_mm512_sub_ps(one, e), _mm512_add_ps(one, e));
    const __m512i sign = _mm512_and_si512(_mm512_castps_si512(x), _mm512_set1_epi32((int)0x80000000u));
    return _mm512_castsi512_ps(_mm512_or_si512(_mm512_castps_si512(t), sign));
}

}  // namespace simd

}  // namespace parakeet_tdt_cpu
