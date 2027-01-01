// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file majorana1_packed.hpp
/// \brief On-the-fly AVX-512 kernel for Majorana-1 (inkling_packed_v1) sub-2-bit weights.

#pragma once

#include <immintrin.h>

#if defined(_MSC_VER)
#define M1_FORCEINLINE __forceinline
#else
#define M1_FORCEINLINE __attribute__((always_inline)) inline
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "nlohmann/json.hpp"
#include "tensor_utils/mapped_file.hpp"

namespace majorana1 {

constexpr int NLAYERS = 24;
constexpr int NEXP = 128;
constexpr int HIDDEN = 2304;
constexpr int INTER = 1152;
constexpr int VOCAB_SIZE = 201024;
constexpr int VOCAB_ACTIVE = 200058;
constexpr int CHAT_START = 200000;
constexpr int TILE = 16;
constexpr float E2M5_SCALE = 2.0f;
constexpr float FP4_DEN = 2688.0f;

// S1_COEFFS[K] for K = 1..4 (index 0 unused)
constexpr uint32_t S1_A0[5] = {0, 0x9097u, 0x7AE6u, 0x7474u, 0x6A78u};
constexpr uint32_t S1_A1[5] = {0, 0x97AEu, 0xC8B3u, 0xAB1Du, 0x85CFu};
constexpr uint32_t V4CC_K1 = 0x9E3779B1u;
constexpr uint32_t V4CC_K2 = 0x85EBCA6Bu;

// =============================================================================
// Scalar & vector conversion helpers (portable across GCC, Clang, and MSVC)
// =============================================================================

M1_FORCEINLINE __m256i m1_bh256_to_si256(__m256bh v) {
    __m256i r;
    std::memcpy(&r, &v, sizeof(r));
    return r;
}

M1_FORCEINLINE __m512bh m1_si512_to_bh512(__m512i v) {
    __m512bh r;
    std::memcpy(&r, &v, sizeof(r));
    return r;
}

M1_FORCEINLINE __m512bh m1_f32_to_bf16_dup(__m512 f) {
    const __m256i x16 = m1_bh256_to_si256(_mm512_cvtneps_pbh(f));
    return m1_si512_to_bh512(_mm512_inserti64x4(_mm512_castsi256_si512(x16), x16, 1));
}

inline float f16_to_f32(uint16_t h) {
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int)h)));
}

inline uint16_t f32_to_f16(float f) {
    return (uint16_t)_mm_cvtsi128_si32(_mm_cvtps_ph(_mm_set_ss(f), _MM_FROUND_TO_NEAREST_INT));
}

inline float round_f16(float f) {
    return f16_to_f32(f32_to_f16(f));
}

inline float bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline const std::array<float, 256>& fp8_e4m3_lut() {
    static const std::array<float, 256> lut = [] {
        std::array<float, 256> t{};
        for (int i = 0; i < 256; ++i) {
            int s = (i >> 7) & 1;
            int e = (i >> 3) & 0xF;
            int m = i & 7;
            float v = 0.0f;
            if (e == 0) {
                v = (float)m * (1.0f / 512.0f);  // subnormal: m/8 * 2^-6
            } else if (e == 15 && m == 7) {
                v = 0.0f;  // NaN guard
            } else {
                v = std::ldexp(1.0f + (float)m / 8.0f, e - 7);
            }
            t[i] = s ? -v : v;
        }
        return t;
    }();
    return lut;
}

inline float decode_e2m5(uint8_t u) {
    const bool neg = (u & 0x80) != 0;
    const int mag = u & 0x7F;
    const int e = mag >> 5;
    const int m = mag & 31;
    double val = (e == 0) ? ((double)m / 32.0) : ((1.0 + (double)m / 32.0) * std::ldexp(1.0, e - 1));
    if (neg) val = -val;
    return (float)(val / (double)E2M5_SCALE);
}

inline float unpack_sign(const uint8_t* bits, int idx) {
    return ((bits[idx >> 3] >> (7 - (idx & 7))) & 1) ? 1.0f : -1.0f;
}

inline void unpack_signs_f32(const uint8_t* bits, int dim, float* out) {
    for (int i = 0; i < dim; ++i) {
        out[i] = ((bits[i >> 3] >> (7 - (i & 7))) & 1) ? 1.0f : -1.0f;
    }
}

inline float dequant_u8_val(uint8_t q, float lo, float hi) {
    const float span = hi - lo;
    return (span < 1e-12f) ? lo : (lo + ((float)q / 255.0f) * span);
}

// =============================================================================
// Memory-mapped safetensors reader with __metadata__
// =============================================================================

class st_file {
public:
    struct tensor {
        std::string dtype;
        std::vector<int64_t> shape;
        const uint8_t* data = nullptr;
        size_t bytes = 0;
    };

    static size_t dtype_byte_size(const std::string& dt, const std::string& path) {
        if (dt == "U8" || dt == "I8" || dt == "F8_E4M3") return 1;
        if (dt == "I16" || dt == "U16" || dt == "F16" || dt == "BF16") return 2;
        if (dt == "I32" || dt == "U32" || dt == "F32") return 4;
        if (dt == "I64" || dt == "U64" || dt == "F64") return 8;
        throw std::runtime_error("majorana1: unsupported dtype " + dt + " in " + path);
    }

    static bool dtype_in(const std::string& dt, std::initializer_list<const char*> allowed) {
        for (const char* a : allowed)
            if (dt == a) return true;
        return false;
    }

    static size_t checked_numel(const std::vector<int64_t>& shape, const std::string& name, const std::string& path) {
        size_t numel = 1;
        for (int64_t d : shape) {
            if (d < 0) throw std::runtime_error("majorana1: negative dim in " + name + " (" + path + ")");
            const size_t ud = (size_t)d;
            if (ud > 0 && numel > SIZE_MAX / ud) {
                throw std::runtime_error("majorana1: shape overflow in " + name + " (" + path + ")");
            }
            numel *= ud;
        }
        return numel;
    }

    void open(const std::string& path) {
        path_ = path;
        if (!std::filesystem::is_regular_file(path)) {
            throw std::runtime_error("majorana1: missing file " + path);
        }
        const uint64_t size_u64 = std::filesystem::file_size(path);
        if (size_u64 < 8) {
            throw std::runtime_error("majorana1: file too small " + path);
        }
        std::ifstream f(path, std::ios::binary);
        if (!f) throw std::runtime_error("majorana1: cannot open " + path);
        uint64_t n = 0;
        f.read(reinterpret_cast<char*>(&n), 8);
        if (!f || n == 0 || n > size_u64 - 8 || n > 64ULL * 1024 * 1024) {
            throw std::runtime_error("majorana1: invalid header length in " + path);
        }
        std::string header((size_t)n, '\0');
        f.read(header.data(), (std::streamsize)n);
        if (!f) throw std::runtime_error("majorana1: truncated header in " + path);
        const size_t size = (size_t)size_u64;
        if (!map_.open(path, 0, size)) throw std::runtime_error("majorana1: cannot map " + path);
        const uint8_t* base = map_.data() + 8 + (size_t)n;
        const auto j = nlohmann::json::parse(header);
        if (!j.is_object()) {
            throw std::runtime_error("majorana1: header must be a JSON object in " + path);
        }
        const uint64_t payload_bytes = size_u64 - 8 - n;
        for (auto it = j.begin(); it != j.end(); ++it) {
            if (it.key() == "__metadata__") {
                if (!it.value().is_object()) {
                    throw std::runtime_error("majorana1: invalid __metadata__ in " + path);
                }
                for (auto mit = it.value().begin(); mit != it.value().end(); ++mit) {
                    if (mit.value().is_string()) meta_[mit.key()] = mit.value().get<std::string>();
                }
                continue;
            }
            if (!it.value().is_object()) {
                throw std::runtime_error("majorana1: invalid tensor entry " + it.key() + " in " + path);
            }
            tensor t;
            t.dtype = it.value().at("dtype").get<std::string>();
            t.shape = it.value().at("shape").get<std::vector<int64_t>>();
            const auto& off_j = it.value().at("data_offsets");
            if (!off_j.is_array() || off_j.size() != 2 ||
                !off_j[0].is_number_integer() || !off_j[1].is_number_integer()) {
                throw std::runtime_error("majorana1: invalid data_offsets for " + it.key() + " in " + path);
            }
            const int64_t off0_s = off_j[0].get<int64_t>();
            const int64_t off1_s = off_j[1].get<int64_t>();
            if (off0_s < 0 || off1_s < off0_s || (uint64_t)off1_s > payload_bytes) {
                throw std::runtime_error("majorana1: tensor " + it.key() + " out of bounds in " + path);
            }
            const size_t numel = checked_numel(t.shape, it.key(), path);
            const size_t elem_bytes = dtype_byte_size(t.dtype, path);
            if (numel > SIZE_MAX / elem_bytes) {
                throw std::runtime_error("majorana1: byte size overflow for " + it.key() + " in " + path);
            }
            t.bytes = (size_t)(off1_s - off0_s);
            if (t.bytes != numel * elem_bytes) {
                throw std::runtime_error("majorana1: byte count mismatch for " + it.key() + " in " + path);
            }
            t.data = base + (size_t)off0_s;
            tensors_[it.key()] = std::move(t);
        }
    }

    bool has(const std::string& name) const { return tensors_.count(name) != 0; }
    bool has_meta(const std::string& name) const { return meta_.count(name) != 0; }
    const std::string& meta(const std::string& name) const {
        auto it = meta_.find(name);
        if (it == meta_.end()) throw std::runtime_error("majorana1: missing meta " + name + " in " + path_);
        return it->second;
    }
    std::string meta_or(const std::string& name, const std::string& def) const {
        auto it = meta_.find(name);
        return it == meta_.end() ? def : it->second;
    }
    const tensor& find(const std::string& name) const {
        auto it = tensors_.find(name);
        if (it == tensors_.end()) throw std::runtime_error("majorana1: missing tensor " + name + " in " + path_);
        return it->second;
    }

    const tensor& expect(const std::string& name, std::initializer_list<const char*> dtypes,
                         const std::vector<int64_t>& shape) const {
        const tensor& t = find(name);
        if (!dtype_in(t.dtype, dtypes)) {
            throw std::runtime_error("majorana1: unexpected dtype " + t.dtype + " for " + name + " in " + path_);
        }
        if (t.shape != shape) {
            throw std::runtime_error("majorana1: unexpected shape for " + name + " in " + path_);
        }
        return t;
    }

    const tensor& expect_rank(const std::string& name, std::initializer_list<const char*> dtypes, size_t rank) const {
        const tensor& t = find(name);
        if (!dtype_in(t.dtype, dtypes)) {
            throw std::runtime_error("majorana1: unexpected dtype " + t.dtype + " for " + name + " in " + path_);
        }
        if (t.shape.size() != rank) {
            throw std::runtime_error("majorana1: unexpected rank for " + name + " in " + path_);
        }
        return t;
    }

    const tensor& expect_scalar(const std::string& name, std::initializer_list<const char*> dtypes) const {
        const tensor& t = find(name);
        if (!dtype_in(t.dtype, dtypes)) {
            throw std::runtime_error("majorana1: unexpected dtype " + t.dtype + " for " + name + " in " + path_);
        }
        if (checked_numel(t.shape, name, path_) != 1) {
            throw std::runtime_error("majorana1: expected scalar tensor " + name + " in " + path_);
        }
        return t;
    }

    const tensor& expect_numel(const std::string& name, std::initializer_list<const char*> dtypes, size_t numel) const {
        const tensor& t = find(name);
        if (!dtype_in(t.dtype, dtypes)) {
            throw std::runtime_error("majorana1: unexpected dtype " + t.dtype + " for " + name + " in " + path_);
        }
        if (checked_numel(t.shape, name, path_) != numel) {
            throw std::runtime_error("majorana1: unexpected element count for " + name + " in " + path_);
        }
        return t;
    }

    template <typename T>
    const T* expect_ptr(const std::string& name, std::initializer_list<const char*> dtypes,
                        const std::vector<int64_t>& shape) const {
        return reinterpret_cast<const T*>(expect(name, dtypes, shape).data);
    }

    template <typename T>
    const T* expect_numel_ptr(const std::string& name, std::initializer_list<const char*> dtypes, size_t numel) const {
        return reinterpret_cast<const T*>(expect_numel(name, dtypes, numel).data);
    }

    template <typename T>
    const T* ptr(const std::string& name) const {
        return reinterpret_cast<const T*>(find(name).data);
    }

    const std::map<std::string, tensor>& tensors() const { return tensors_; }

private:
    std::string path_;
    mapped_file map_;
    std::map<std::string, std::string> meta_;
    std::map<std::string, tensor> tensors_;
};

// =============================================================================
// Orthogonal transforms: FWHT (pow2, radix-12, radix-20), rot_inv, DCT-9
// =============================================================================

struct hadamard_tables {
    alignas(64) float h12[12][12];
    alignas(64) float h20[20][20];
    alignas(64) float dct9[9][9];

    hadamard_tables() {
        // H12 (scaled by 1/sqrt(12))
        {
            const int chi[5] = {0, 1, -1, -1, 1};
            double C[6][6] = {};
            for (int i = 1; i < 6; ++i) { C[0][i] = 1.0; C[i][0] = 1.0; }
            for (int i = 0; i < 5; ++i)
                for (int j = 0; j < 5; ++j)
                    C[i + 1][j + 1] = chi[(i - j + 5) % 5];
            const double A[2][2] = {{1.0, 1.0}, {1.0, -1.0}};
            const double B[2][2] = {{1.0, -1.0}, {-1.0, -1.0}};
            const double inv = 1.0 / std::sqrt(12.0);
            for (int i = 0; i < 6; ++i)
                for (int j = 0; j < 6; ++j)
                    for (int a = 0; a < 2; ++a)
                        for (int b = 0; b < 2; ++b)
                            h12[2 * i + a][2 * j + b] = (float)((C[i][j] * A[a][b] + (i == j ? B[a][b] : 0.0)) * inv);
        }
        // H20 (scaled by 1/sqrt(20))
        {
            int els[9][2];
            int idx = 0;
            for (int a = 0; a < 3; ++a)
                for (int b = 0; b < 3; ++b) { els[idx][0] = a; els[idx][1] = b; ++idx; }
            bool sq[3][3] = {};
            for (int i = 0; i < 9; ++i) {
                if (els[i][0] == 0 && els[i][1] == 0) continue;
                int u0 = els[i][0], u1 = els[i][1];
                int p0 = ((u0 * u0 - u1 * u1) % 3 + 3) % 3;
                int p1 = ((2 * u0 * u1) % 3 + 3) % 3;
                sq[p0][p1] = true;
            }
            double C[10][10] = {};
            for (int i = 1; i < 10; ++i) { C[0][i] = 1.0; C[i][0] = 1.0; }
            for (int i = 0; i < 9; ++i) {
                for (int j = 0; j < 9; ++j) {
                    if (i == j) continue;
                    int d0 = ((els[i][0] - els[j][0]) % 3 + 3) % 3;
                    int d1 = ((els[i][1] - els[j][1]) % 3 + 3) % 3;
                    C[i + 1][j + 1] = sq[d0][d1] ? 1.0 : -1.0;
                }
            }
            const double A[2][2] = {{1.0, 1.0}, {1.0, -1.0}};
            const double B[2][2] = {{1.0, -1.0}, {-1.0, -1.0}};
            const double inv = 1.0 / std::sqrt(20.0);
            for (int i = 0; i < 10; ++i)
                for (int j = 0; j < 10; ++j)
                    for (int a = 0; a < 2; ++a)
                        for (int b = 0; b < 2; ++b)
                            h20[2 * i + a][2 * j + b] = (float)((C[i][j] * A[a][b] + (i == j ? B[a][b] : 0.0)) * inv);
        }
        // DCT-9
        {
            constexpr double PI = 3.14159265358979323846;
            for (int k = 0; k < 9; ++k) {
                const double s = (k == 0) ? std::sqrt(1.0 / 9.0) : std::sqrt(2.0 / 9.0);
                for (int n = 0; n < 9; ++n) {
                    dct9[k][n] = (float)(std::cos(PI * k * (n + 0.5) / 9.0) * s);
                }
            }
        }
    }
};

inline const hadamard_tables& htables() {
    static const hadamard_tables t;
    return t;
}

inline void fwht_pow2_inplace(float* x, int N) {
    for (int h = 1; h < N; h <<= 1) {
        if (h >= 16) {
            for (int i = 0; i < N; i += 2 * h) {
                float* p0 = x + i;
                float* p1 = x + i + h;
                for (int j = 0; j < h; j += 16) {
                    __m512 a = _mm512_loadu_ps(p0 + j);
                    __m512 b = _mm512_loadu_ps(p1 + j);
                    _mm512_storeu_ps(p0 + j, _mm512_add_ps(a, b));
                    _mm512_storeu_ps(p1 + j, _mm512_sub_ps(a, b));
                }
            }
        } else {
            for (int i = 0; i < N; i += 2 * h) {
                for (int j = 0; j < h; ++j) {
                    float a = x[i + j];
                    float b = x[i + j + h];
                    x[i + j] = a + b;
                    x[i + j + h] = a - b;
                }
            }
        }
    }
    const float inv = 1.0f / std::sqrt((float)N);
    if (N >= 16) {
        __m512 vinv = _mm512_set1_ps(inv);
        for (int i = 0; i < N; i += 16) {
            _mm512_storeu_ps(x + i, _mm512_mul_ps(_mm512_loadu_ps(x + i), vinv));
        }
    } else {
        for (int i = 0; i < N; ++i) x[i] *= inv;
    }
}

inline void fwht_1d_inplace(float* x, int N) {
    if ((N & (N - 1)) == 0) {
        fwht_pow2_inplace(x, N);
        return;
    }
    const int radix = (N % 12 == 0 && ((N / 12) & (N / 12 - 1)) == 0 && N / 12 > 0) ? 12 : 20;
    const int M = N / radix;
    if (M > 1) {
        for (int r = 0; r < radix; ++r) {
            fwht_pow2_inplace(x + r * M, M);
        }
    }
    alignas(64) float tmp[4096];
    float* out = (N <= 4096) ? tmp : nullptr;
    std::vector<float> heap_tmp;
    if (!out) {
        heap_tmp.resize(N);
        out = heap_tmp.data();
    }
    const auto& ht = htables();
    if (radix == 12) {
        for (int a = 0; a < 12; ++a) {
            float* dst = out + a * M;
            if ((M & 15) == 0) {
                for (int b = 0; b < M; b += 16) {
                    __m512 acc = _mm512_mul_ps(_mm512_set1_ps(ht.h12[a][0]), _mm512_loadu_ps(x + b));
                    for (int c = 1; c < 12; ++c) {
                        acc = _mm512_fmadd_ps(_mm512_set1_ps(ht.h12[a][c]), _mm512_loadu_ps(x + c * M + b), acc);
                    }
                    _mm512_storeu_ps(dst + b, acc);
                }
            } else {
                for (int b = 0; b < M; ++b) {
                    float acc = 0.0f;
                    for (int c = 0; c < 12; ++c) acc += ht.h12[a][c] * x[c * M + b];
                    dst[b] = acc;
                }
            }
        }
    } else {
        for (int a = 0; a < 20; ++a) {
            float* dst = out + a * M;
            if ((M & 15) == 0) {
                for (int b = 0; b < M; b += 16) {
                    __m512 acc = _mm512_mul_ps(_mm512_set1_ps(ht.h20[a][0]), _mm512_loadu_ps(x + b));
                    for (int c = 1; c < 20; ++c) {
                        acc = _mm512_fmadd_ps(_mm512_set1_ps(ht.h20[a][c]), _mm512_loadu_ps(x + c * M + b), acc);
                    }
                    _mm512_storeu_ps(dst + b, acc);
                }
            } else {
                for (int b = 0; b < M; ++b) {
                    float acc = 0.0f;
                    for (int c = 0; c < 20; ++c) acc += ht.h20[a][c] * x[c * M + b];
                    dst[b] = acc;
                }
            }
        }
    }
    std::memcpy(x, out, (size_t)N * sizeof(float));
}

inline void validate_rot_block(int dim, int block, const std::string& ctx) {
    if (dim <= 0 || block < 0 || (block > 0 && (dim % block) != 0)) {
        throw std::runtime_error("majorana1: invalid rot block " + std::to_string(block) +
                                 " for dim " + std::to_string(dim) + " in " + ctx);
    }
    const int b = (block == 0) ? dim : block;
    auto is_pow2 = [](int x) { return x > 0 && (x & (x - 1)) == 0; };
    if (!is_pow2(b) && !(b % 12 == 0 && is_pow2(b / 12)) && !(b % 20 == 0 && is_pow2(b / 20))) {
        throw std::runtime_error("majorana1: unsupported FWHT block size " + std::to_string(b) + " in " + ctx);
    }
}

inline void rot_inv_1d_inplace(float* x, int N, int block) {
    if (block <= 0 || block == N) {
        fwht_1d_inplace(x, N);
        return;
    }
    for (int off = 0; off < N; off += block) {
        fwht_1d_inplace(x + off, block);
    }
}

// =============================================================================
// Wave map cache (matches decode.py:_wave_map identically)
// =============================================================================

inline const std::vector<uint16_t>& get_wave_map(int rb, int cb) {
    if (rb < 1 || cb < 1) {
        throw std::runtime_error("majorana1: invalid wave_map grid " + std::to_string(rb) + "x" + std::to_string(cb));
    }
    static std::map<std::pair<int, int>, std::vector<uint16_t>> cache;
    auto key = std::make_pair(rb, cb);
    auto it = cache.find(key);
    if (it != cache.end()) return it->second;
    std::vector<std::vector<std::pair<int, int>>> waves;
    waves.reserve((size_t)(rb + cb));
    for (int r = rb - 1; r >= 0; --r) {
        std::vector<std::pair<int, int>> pos;
        int cr = r, cc = cb - 1;
        while (cr < rb && cc >= 0) {
            pos.emplace_back(cr, cc);
            ++cr;
            --cc;
        }
        waves.push_back(std::move(pos));
    }
    for (int c = cb - 2; c >= 0; --c) {
        std::vector<std::pair<int, int>> pos;
        int cr = 0, cc = c;
        while (cr < rb && cc >= 0) {
            pos.emplace_back(cr, cc);
            ++cr;
            --cc;
        }
        waves.push_back(std::move(pos));
    }
    waves.insert(waves.begin() + rb, waves[rb - 1]);
    std::vector<uint16_t> idx((size_t)rb * cb, 0);
    for (int w = 0; w < (int)waves.size(); ++w) {
        for (const auto& [jm, jn] : waves[w]) {
            idx[(size_t)jm * cb + jn] = (uint16_t)w;
        }
    }
    return cache.emplace(key, std::move(idx)).first->second;
}

// =============================================================================
// Codebooks (mmap'd F16 v4 tables + 128-entry padded F32 v1 tables)
// =============================================================================

struct v1_table {
    alignas(64) float t[128];  // entries 0..126 valid, 127 = 0
    int K = 1;
};

struct codebooks {
    st_file file;
    // v4_lut[tbits] points directly to mmap'd F16[65536][4] or expanded v4cc.t256 viewed as uint64_t[65536]
    const uint64_t* v4_f16[11] = {};
    // BF16 mirror of v4 codebooks (512 KiB/rate) for fast vdpbf16ps matvec
    std::vector<uint64_t> v4_bf16_storage[11];
    std::vector<uint64_t> v4cc_f16_storage;
    std::vector<uint64_t> v4cc_bf16_storage;
    const uint64_t* v4_bf16[11] = {};
    v1_table v1_exp[5];  // v1.e.k1..k4
    v1_table v1_ne[5];   // v1.s.k1..k4
    bool v1_exp_loaded[5] = {};
    bool v1_ne_loaded[5] = {};

    void load(const std::string& path) {
        file.open(path);
        const struct { const char* name; int tbits; } v4_specs[] = {
            {"v4.050", 2}, {"v4.075", 3}, {"v4.100", 4}, {"v4.125", 5},
            {"v4.150", 6}, {"v4.175", 7}, {"v4.200", 8}, {"v4.225", 9}, {"v4.250", 10},
        };
        auto build_bf16_mirror = [](const uint16_t* src, uint16_t* dst) {
            for (size_t i = 0; i < 65536 * 4; i += 16) {
                const __m256i h = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
                const __m512 f = _mm512_cvtph_ps(h);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), m1_bh256_to_si256(_mm512_cvtneps_pbh(f)));
            }
        };
        if (file.has("v4cc.t256")) {
            const uint16_t* t256 = file.expect_ptr<uint16_t>("v4cc.t256", {"F16"}, {256});
            v4cc_f16_storage.resize(65536);
            uint16_t* f16_dst = reinterpret_cast<uint16_t*>(v4cc_f16_storage.data());
            for (uint32_t s = 0; s < 65536; ++s) {
                const uint32_t x1 = s * V4CC_K1;
                const uint32_t x2 = s * V4CC_K2;
                f16_dst[(size_t)s * 4 + 0] = t256[(x1 >> 16) & 255u];
                f16_dst[(size_t)s * 4 + 1] = t256[(x1 >> 24) & 255u];
                f16_dst[(size_t)s * 4 + 2] = t256[(x2 >> 16) & 255u];
                f16_dst[(size_t)s * 4 + 3] = t256[(x2 >> 24) & 255u];
            }
            v4cc_bf16_storage.resize(65536);
            build_bf16_mirror(f16_dst, reinterpret_cast<uint16_t*>(v4cc_bf16_storage.data()));
            for (const auto& sp : v4_specs) {
                v4_f16[sp.tbits] = v4cc_f16_storage.data();
                v4_bf16[sp.tbits] = v4cc_bf16_storage.data();
            }
        } else {
            for (const auto& sp : v4_specs) {
                if (file.has(sp.name)) {
                    v4_f16[sp.tbits] = file.expect_ptr<uint64_t>(sp.name, {"F16"}, {65536, 4});
                    v4_bf16_storage[sp.tbits].resize(65536);
                    build_bf16_mirror(reinterpret_cast<const uint16_t*>(v4_f16[sp.tbits]),
                                      reinterpret_cast<uint16_t*>(v4_bf16_storage[sp.tbits].data()));
                    v4_bf16[sp.tbits] = v4_bf16_storage[sp.tbits].data();
                }
            }
        }
        auto build_v1 = [&](const std::string& key, int K, v1_table& dst, bool& loaded) {
            if (!file.has(key)) return;
            dst.K = K;
            const uint8_t* tlo = file.expect_ptr<uint8_t>(key, {"U8"}, {64});
            for (int i = 0; i < 64; ++i) dst.t[i] = decode_e2m5(tlo[i]);
            for (int i = 0; i < 63; ++i) dst.t[64 + i] = -dst.t[62 - i];
            dst.t[127] = 0.0f;
            loaded = true;
        };
        for (int K = 1; K <= 4; ++K) {
            build_v1("v1.e.k" + std::to_string(K), K, v1_exp[K], v1_exp_loaded[K]);
            build_v1("v1.s.k" + std::to_string(K), K, v1_ne[K], v1_ne_loaded[K]);
        }
    }
};

// =============================================================================
// Core AVX-512 tile dot-product kernels
// =============================================================================

// Extract one 16-bit trellis state at compile-time step S for v4 (steps=64, n_words = 4*TBITS)
template <int TBITS, int S>
M1_FORCEINLINE uint16_t extract_v4_state(const uint16_t* tw) {
    constexpr int n_words = 4 * TBITS;
    constexpr int bit_pos = S * TBITS;
    constexpr int w = bit_pos >> 4;
    constexpr int r = bit_pos & 15;
    constexpr int w1 = (w + 1 < n_words) ? (w + 1) : 0;
    const uint32_t pair = ((uint32_t)tw[w] << 16) | (uint32_t)tw[w1];
    return (uint16_t)((pair >> (16 - r)) & 0xFFFFu);
}

template <int TBITS>
M1_FORCEINLINE void extract_v4_tile_states(const uint16_t* tw, uint16_t qs[64]) {
    auto step8 = [&]<int B>() {
        qs[B + 0] = extract_v4_state<TBITS, B + 0>(tw);
        qs[B + 1] = extract_v4_state<TBITS, B + 1>(tw);
        qs[B + 2] = extract_v4_state<TBITS, B + 2>(tw);
        qs[B + 3] = extract_v4_state<TBITS, B + 3>(tw);
        qs[B + 4] = extract_v4_state<TBITS, B + 4>(tw);
        qs[B + 5] = extract_v4_state<TBITS, B + 5>(tw);
        qs[B + 6] = extract_v4_state<TBITS, B + 6>(tw);
        qs[B + 7] = extract_v4_state<TBITS, B + 7>(tw);
    };
    step8.template operator()<0>();  step8.template operator()<8>();
    step8.template operator()<16>(); step8.template operator()<24>();
    step8.template operator()<32>(); step8.template operator()<40>();
    step8.template operator()<48>(); step8.template operator()<56>();
}

// Horizontal sum of low 8 floats and high 8 floats of one __m512 (2 rows packed into 1 acc)
M1_FORCEINLINE void reduce_pair_rows(__m512 acc, float& out0, float& out1) {
    const __m256 lo = _mm512_castps512_ps256(acc);
    const __m256 hi = _mm512_extractf32x8_ps(acc, 1);
    auto hsum8 = [](__m256 v) -> float {
        __m128 a = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
        a = _mm_add_ps(a, _mm_movehl_ps(a, a));
        a = _mm_add_ss(a, _mm_shuffle_ps(a, a, 1));
        return _mm_cvtss_f32(a);
    };
    out0 = hsum8(lo);
    out1 = hsum8(hi);
}

// Compute y_rot[rb0*16 .. rb1*16) = (C_v4 * wave_gamma) @ x_rot using BF16 v4 LUT + vdpbf16ps!
// 8 accumulators hold all 16 rows (2 rows/ZMM), prefetching 2 row-pairs (16 lookups) ahead to hide L2 latency.
template <int TBITS>
inline void matvec_v4_rows(
    const uint16_t* trellis,
    const uint16_t* wave_gamma_f16,
    const uint16_t* wmap,
    const uint64_t* lut_bf16,
    int rb0, int rb1, int cb,
    const float* x_rot,
    float* y_rot) {
    constexpr int n_words = 4 * TBITS;
    for (int r = rb0; r < rb1; ++r) {
        __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
        __m512 acc2 = _mm512_setzero_ps(), acc3 = _mm512_setzero_ps();
        __m512 acc4 = _mm512_setzero_ps(), acc5 = _mm512_setzero_ps();
        __m512 acc6 = _mm512_setzero_ps(), acc7 = _mm512_setzero_ps();

        const uint16_t* tw = trellis + (size_t)r * cb * n_words;
        const uint16_t* wm = wmap + (size_t)r * cb;

        for (int c = 0; c < cb; ++c, tw += n_words) {
            uint16_t qs[64];
            extract_v4_tile_states<TBITS>(tw, qs);

            const float g = f16_to_f32(wave_gamma_f16[wm[c]]);
            const __m512 x_sc = _mm512_mul_ps(_mm512_loadu_ps(x_rot + c * 16), _mm512_set1_ps(g));
            const __m512bh x32 = m1_f32_to_bf16_dup(x_sc);

            auto pair_dot = [&](int p, __m512& acc) {
                const int b = p * 8;
                const __m512bh w32 = m1_si512_to_bh512(_mm512_set_epi64(
                    (long long)lut_bf16[qs[b + 7]], (long long)lut_bf16[qs[b + 6]],
                    (long long)lut_bf16[qs[b + 5]], (long long)lut_bf16[qs[b + 4]],
                    (long long)lut_bf16[qs[b + 3]], (long long)lut_bf16[qs[b + 2]],
                    (long long)lut_bf16[qs[b + 1]], (long long)lut_bf16[qs[b + 0]]));
                acc = _mm512_dpbf16_ps(acc, w32, x32);
            };
            pair_dot(0, acc0); pair_dot(1, acc1);
            pair_dot(2, acc2); pair_dot(3, acc3);
            pair_dot(4, acc4); pair_dot(5, acc5);
            pair_dot(6, acc6); pair_dot(7, acc7);
        }

        float* dst = y_rot + r * 16;
        reduce_pair_rows(acc0, dst[0], dst[1]);
        reduce_pair_rows(acc1, dst[2], dst[3]);
        reduce_pair_rows(acc2, dst[4], dst[5]);
        reduce_pair_rows(acc3, dst[6], dst[7]);
        reduce_pair_rows(acc4, dst[8], dst[9]);
        reduce_pair_rows(acc5, dst[10], dst[11]);
        reduce_pair_rows(acc6, dst[12], dst[13]);
        reduce_pair_rows(acc7, dst[14], dst[15]);
    }
}

inline uint16_t f32_to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

// Pure-register 32-lane 16-bit BF16 v1 decoder using ONLY 2 ZMMs for LUT + AVX512_VBMI2 + AVX512_BF16!
// e2m5 has 5-bit mantissa -> BF16 (7-bit mantissa) is 100% bit-exact!
// Decodes 32 weights (2 full rows of a 16x16 tile) in ~10 AVX-512 instructions with ZERO memory loads.
struct v1_bf16_lut {
    __m512i t0, t1;  // 64 BF16 entries: t0 = [0..31], t1 = [32..63]
    __m512i va0, va1, v63, v126, sign16;

    v1_bf16_lut() = default;
    explicit v1_bf16_lut(const v1_table& tbl) {
        alignas(64) uint16_t bf[64];
        for (int i = 0; i < 64; ++i) bf[i] = f32_to_bf16(tbl.t[i]);
        t0 = _mm512_load_si512(bf);
        t1 = _mm512_load_si512(bf + 32);
        va0 = _mm512_set1_epi16((short)S1_A0[tbl.K]);
        va1 = _mm512_set1_epi16((short)S1_A1[tbl.K]);
        v63 = _mm512_set1_epi16(63);
        v126 = _mm512_set1_epi16(126);
        sign16 = _mm512_set1_epi16((short)0x8000);
    }

    M1_FORCEINLINE __m512bh decode32(__m512i q32) const {
        const __m512i x0 = _mm512_srli_epi16(_mm512_mullo_epi16(q32, va0), 10);
        const __m512i x1 = _mm512_srli_epi16(_mm512_mullo_epi16(q32, va1), 10);
        const __m512i idx = _mm512_add_epi16(x0, x1);
        const __mmask32 m_neg = _mm512_cmpgt_epi16_mask(idx, v63);
        const __m512i mag = _mm512_mask_sub_epi16(idx, m_neg, v126, idx);
        const __m512i val = _mm512_permutex2var_epi16(t0, mag, t1);
        return m1_si512_to_bh512(_mm512_mask_add_epi16(val, m_neg, val, sign16));
    }
};

// Compile-time helpers to extract 32 x uint16 trellis states (2 consecutive rows: 2*p and 2*p+1)
// using AVX512_VBMI2 VPSHLDVW (_mm512_shldv_epi16):
//   dst[i] = (((uint32_t)hi[i] << 16) | lo[i]) << r[i] >> 16  (exact MSB-first 16-bit extraction!)
template <int K>
struct v1_pair_extractor {
    __m512i idx_hi, idx_lo, shifts;

    v1_pair_extractor() {
        alignas(64) uint16_t hi[32], lo[32], sh[32];
        for (int i = 0; i < 32; ++i) {
            const int bit_pos = i * K;
            hi[i] = (uint16_t)(bit_pos >> 4);
            lo[i] = (uint16_t)((bit_pos >> 4) + 1);
            sh[i] = (uint16_t)(bit_pos & 15);
        }
        idx_hi = _mm512_load_si512(hi);
        idx_lo = _mm512_load_si512(lo);
        shifts = _mm512_load_si512(sh);
    }

    // Load 2*K + 1 words starting at tw + (2*K)*p (wrapping the last word of p==7 to tw[0])
    template <int P>
    M1_FORCEINLINE __m512i extract_pair(const uint16_t* tw) const {
        constexpr int base = 2 * K * P;
        __m512i v;
        if constexpr (K == 1) {
            // 2*1 + 1 = 3 words (6 bytes)
            alignas(16) uint16_t tmp[8] = {
                tw[base + 0], tw[base + 1], (P < 7) ? tw[base + 2] : tw[0], 0, 0, 0, 0, 0
            };
            v = _mm512_castsi128_si512(_mm_load_si128(reinterpret_cast<const __m128i*>(tmp)));
        } else if constexpr (K == 2) {
            // 2*2 + 1 = 5 words (10 bytes)
            if constexpr (P < 7) {
                v = _mm512_castsi128_si512(_mm_loadu_si128(reinterpret_cast<const __m128i*>(tw + base)));
            } else {
                __m128i r = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(tw + base));
                r = _mm_insert_epi16(r, (int)tw[0], 4);
                v = _mm512_castsi128_si512(r);
            }
        } else if constexpr (K == 3) {
            // 2*3 + 1 = 7 words (14 bytes)
            if constexpr (P < 7) {
                v = _mm512_castsi128_si512(_mm_loadu_si128(reinterpret_cast<const __m128i*>(tw + base)));
            } else {
                alignas(16) uint16_t tmp[8] = {
                    tw[base + 0], tw[base + 1], tw[base + 2], tw[base + 3],
                    tw[base + 4], tw[base + 5], tw[0], 0
                };
                v = _mm512_castsi128_si512(_mm_load_si128(reinterpret_cast<const __m128i*>(tmp)));
            }
        } else {
            static_assert(K == 4);
            // 2*4 + 1 = 9 words (18 bytes)
            if constexpr (P < 7) {
                v = _mm512_castsi256_si512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(tw + base)));
            } else {
                __m128i lo8 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(tw + base));
                __m128i hi1 = _mm_cvtsi32_si128((int)tw[0]);
                v = _mm512_castsi256_si512(_mm256_set_m128i(hi1, lo8));
            }
        }
        const __m512i w_hi = _mm512_permutexvar_epi16(idx_hi, v);
        const __m512i w_lo = _mm512_permutexvar_epi16(idx_lo, v);
        return _mm512_shldv_epi16(w_hi, w_lo, shifts);
    }
};

// Keep pure-FP32 16-lane decoder for single-row embed decode (runs once per token, ~3 us)
struct v1_reg_lut {
    __m512 t0, t1, t2, t3;
    __m512i va0, va1, mask16, v63, v126, bit5, sign_bit;

    explicit v1_reg_lut(const v1_table& tbl) {
        t0 = _mm512_load_ps(tbl.t + 0);
        t1 = _mm512_load_ps(tbl.t + 16);
        t2 = _mm512_load_ps(tbl.t + 32);
        t3 = _mm512_load_ps(tbl.t + 48);
        va0 = _mm512_set1_epi32((int)S1_A0[tbl.K]);
        va1 = _mm512_set1_epi32((int)S1_A1[tbl.K]);
        mask16 = _mm512_set1_epi32(0xFFFF);
        v63 = _mm512_set1_epi32(63);
        v126 = _mm512_set1_epi32(126);
        bit5 = _mm512_set1_epi32(32);
        sign_bit = _mm512_set1_epi32((int)0x80000000u);
    }

    M1_FORCEINLINE __m512 decode16(__m512i q16) const {
        const __m512i x0 = _mm512_srli_epi32(_mm512_and_si512(_mm512_mullo_epi32(q16, va0), mask16), 10);
        const __m512i x1 = _mm512_srli_epi32(_mm512_and_si512(_mm512_mullo_epi32(q16, va1), mask16), 10);
        const __m512i idx = _mm512_add_epi32(x0, x1);
        const __mmask16 m_neg = _mm512_cmpgt_epi32_mask(idx, v63);
        const __m512i mag_idx = _mm512_mask_sub_epi32(idx, m_neg, v126, idx);
        const __m512 v01 = _mm512_permutex2var_ps(t0, mag_idx, t1);
        const __m512 v23 = _mm512_permutex2var_ps(t2, mag_idx, t3);
        const __mmask16 m5 = _mm512_test_epi32_mask(mag_idx, bit5);
        const __m512i val = _mm512_castps_si512(_mm512_mask_blend_ps(m5, v01, v23));
        return _mm512_castsi512_ps(_mm512_mask_xor_epi32(val, m_neg, val, sign_bit));
    }
};

// Extract 16 consecutive v1 states for row r (0..15) of a 16x16 tile (n_words = 16*K)
// Vectorized: avoids scalar _mm512_setr_epi32 lane-packing overhead.
template <int K>
M1_FORCEINLINE __m512i extract_v1_row_states(const uint16_t* tw, int r) {
    const __m512i mask16 = _mm512_set1_epi32(0xFFFF);
    if constexpr (K == 1) {
        const uint32_t w0 = tw[r];
        const uint32_t w1 = tw[(r + 1) & 15];
        const __m512i pairs = _mm512_set1_epi32((int)((w0 << 16) | w1));
        const __m512i sh = _mm512_setr_epi32(16, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1);
        return _mm512_and_si512(_mm512_srlv_epi32(pairs, sh), mask16);
    } else if constexpr (K == 2) {
        const int b = 2 * r;
        const int p0 = (int)(((uint32_t)tw[b] << 16) | (uint32_t)tw[b + 1]);
        const int p1 = (int)(((uint32_t)tw[b + 1] << 16) | (uint32_t)tw[(b + 2) & 31]);
        const __m512i pairs = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set1_epi32(p0)),
                                                 _mm256_set1_epi32(p1), 1);
        const __m512i sh = _mm512_setr_epi32(16, 14, 12, 10, 8, 6, 4, 2, 16, 14, 12, 10, 8, 6, 4, 2);
        return _mm512_and_si512(_mm512_srlv_epi32(pairs, sh), mask16);
    } else if constexpr (K == 3) {
        const int b = 3 * r;
        const int p0 = (int)(((uint32_t)tw[b] << 16) | (uint32_t)tw[b + 1]);
        const int p1 = (int)(((uint32_t)tw[b + 1] << 16) | (uint32_t)tw[b + 2]);
        const int p2 = (int)(((uint32_t)tw[b + 2] << 16) | (uint32_t)tw[(b + 3 == 48) ? 0 : (b + 3)]);
        const __m128i p012 = _mm_setr_epi32(p0, p1, p2, 0);
        const __m512i perm = _mm512_setr_epi32(0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2);
        const __m512i pairs = _mm512_permutexvar_epi32(perm, _mm512_castsi128_si512(p012));
        const __m512i sh = _mm512_setr_epi32(16, 13, 10, 7, 4, 1,
                                             14, 11, 8, 5, 2,
                                             15, 12, 9, 6, 3);
        return _mm512_and_si512(_mm512_srlv_epi32(pairs, sh), mask16);
    } else {
        static_assert(K == 4);
        const int b = 4 * r;
        __m128i v_lo, v_hi;
        if (r < 15) [[likely]] {
            const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(tw + b));
            v_lo = _mm_cvtepu16_epi32(raw);
            v_hi = _mm_cvtepu16_epi32(_mm_srli_si128(raw, 2));
        } else {
            const __m128i raw = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(tw + 60));
            v_lo = _mm_cvtepu16_epi32(raw);
            v_hi = _mm_insert_epi32(_mm_srli_si128(v_lo, 4), (int)tw[0], 3);
        }
        const __m128i p0123 = _mm_or_si128(_mm_slli_epi32(v_lo, 16), v_hi);
        const __m512i perm = _mm512_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3);
        const __m512i pairs = _mm512_permutexvar_epi32(perm, _mm512_castsi128_si512(p0123));
        const __m512i sh = _mm512_setr_epi32(16, 12, 8, 4, 16, 12, 8, 4,
                                             16, 12, 8, 4, 16, 12, 8, 4);
        return _mm512_and_si512(_mm512_srlv_epi32(pairs, sh), mask16);
    }
}

template <int K>
inline void matvec_v1_rows(
    const uint16_t* trellis,
    const uint16_t* wave_gamma_f16,
    const uint16_t* wmap,
    const v1_table& tbl,
    int rb0, int rb1, int cb,
    const float* x_rot,
    float* y_rot) {
    constexpr int n_words = 16 * K;
    const v1_bf16_lut rlut(tbl);
    const v1_pair_extractor<K> ext;

    for (int r = rb0; r < rb1; ++r) {
        // 8 accumulators hold all 16 output rows (2 rows per ZMM: lo8 = row 2p, hi8 = row 2p+1)
        __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
        __m512 acc2 = _mm512_setzero_ps(), acc3 = _mm512_setzero_ps();
        __m512 acc4 = _mm512_setzero_ps(), acc5 = _mm512_setzero_ps();
        __m512 acc6 = _mm512_setzero_ps(), acc7 = _mm512_setzero_ps();

        const uint16_t* tw = trellis + (size_t)r * cb * n_words;
        const uint16_t* wm = wmap + (size_t)r * cb;

        for (int c = 0; c < cb; ++c, tw += n_words) {
            const float g = f16_to_f32(wave_gamma_f16[wm[c]]);
            const __m512 x_sc = _mm512_mul_ps(_mm512_loadu_ps(x_rot + c * 16), _mm512_set1_ps(g));
            const __m512bh x32 = m1_f32_to_bf16_dup(x_sc);

            acc0 = _mm512_dpbf16_ps(acc0, rlut.decode32(ext.template extract_pair<0>(tw)), x32);
            acc1 = _mm512_dpbf16_ps(acc1, rlut.decode32(ext.template extract_pair<1>(tw)), x32);
            acc2 = _mm512_dpbf16_ps(acc2, rlut.decode32(ext.template extract_pair<2>(tw)), x32);
            acc3 = _mm512_dpbf16_ps(acc3, rlut.decode32(ext.template extract_pair<3>(tw)), x32);
            acc4 = _mm512_dpbf16_ps(acc4, rlut.decode32(ext.template extract_pair<4>(tw)), x32);
            acc5 = _mm512_dpbf16_ps(acc5, rlut.decode32(ext.template extract_pair<5>(tw)), x32);
            acc6 = _mm512_dpbf16_ps(acc6, rlut.decode32(ext.template extract_pair<6>(tw)), x32);
            acc7 = _mm512_dpbf16_ps(acc7, rlut.decode32(ext.template extract_pair<7>(tw)), x32);
        }

        float* dst = y_rot + r * 16;
        reduce_pair_rows(acc0, dst[0], dst[1]);
        reduce_pair_rows(acc1, dst[2], dst[3]);
        reduce_pair_rows(acc2, dst[4], dst[5]);
        reduce_pair_rows(acc3, dst[6], dst[7]);
        reduce_pair_rows(acc4, dst[8], dst[9]);
        reduce_pair_rows(acc5, dst[10], dst[11]);
        reduce_pair_rows(acc6, dst[12], dst[13]);
        reduce_pair_rows(acc7, dst[14], dst[15]);
    }
}

// =============================================================================
// Full Matrix Descriptor + On-the-fly Matvec (v4, v1, fp4, mxfp8, attn+rc)
// =============================================================================

enum class mat_kind : uint8_t {
    none = 0,
    trellis_v4 = 1,
    trellis_v1 = 2,
    fp4 = 3,
    mxfp8 = 4,
};

struct packed_matrix {
    mat_kind kind = mat_kind::none;
    int m = 0, n = 0;
    int rot_in = 0, rot_out = 0;
    int tbits = 0;  // v4: 2..10, v1: K = 1..4
    bool output_scale_fp16 = false;

    // Trellis fields
    const uint16_t* trellis = nullptr;
    const uint16_t* wave_gamma = nullptr;
    const uint16_t* wmap = nullptr;
    const uint8_t* su_bits = nullptr;
    const uint8_t* sv_bits = nullptr;
    float wscale = 1.0f;
    const uint64_t* v4_lut = nullptr;
    const uint64_t* v4_lut_bf16 = nullptr;
    const v1_table* v1_tbl = nullptr;

    // Optional attn row/col u8 rescaling (has_rc)
    bool has_rc = false;
    const uint8_t* r_u8 = nullptr;
    float r_lo = 0.0f, r_hi = 0.0f;
    const uint8_t* c_u8 = nullptr;
    float c_lo = 0.0f, c_hi = 0.0f;

    // FP4 fields
    const uint8_t* fp4_codes = nullptr;   // [m, n/2]
    const uint8_t* fp4_scales = nullptr;  // [m, n/16] E4M3FN
    float fp4_amax = 0.0f;
    const float* fp4_mult_f32 = nullptr;  // optional
    const uint16_t* fp4_mult_f16 = nullptr;
    const uint16_t* fp4_mult_bf16 = nullptr;
    int fp4_mult_mode = 0;  // 0=none, 1=scalar, 2=row[m], 3=col[n], 4=full[m,n]

    // MXFP8 fields (block = 32)
    const uint8_t* mx_v = nullptr;  // [m, n] E4M3FN
    const uint8_t* mx_s = nullptr;  // [m, n/32] u8 exp+127
};

inline void dispatch_v4_rows(const packed_matrix& M, int rb0, int rb1, const float* x_rot, float* y_rot) {
    const int cb = M.n / TILE;
    const uint64_t* lut = M.v4_lut_bf16 ? M.v4_lut_bf16 : M.v4_lut;
    switch (M.tbits) {
        case 2:  matvec_v4_rows<2>(M.trellis, M.wave_gamma, M.wmap, lut, rb0, rb1, cb, x_rot, y_rot); break;
        case 3:  matvec_v4_rows<3>(M.trellis, M.wave_gamma, M.wmap, lut, rb0, rb1, cb, x_rot, y_rot); break;
        case 4:  matvec_v4_rows<4>(M.trellis, M.wave_gamma, M.wmap, lut, rb0, rb1, cb, x_rot, y_rot); break;
        case 5:  matvec_v4_rows<5>(M.trellis, M.wave_gamma, M.wmap, lut, rb0, rb1, cb, x_rot, y_rot); break;
        case 6:  matvec_v4_rows<6>(M.trellis, M.wave_gamma, M.wmap, lut, rb0, rb1, cb, x_rot, y_rot); break;
        case 7:  matvec_v4_rows<7>(M.trellis, M.wave_gamma, M.wmap, lut, rb0, rb1, cb, x_rot, y_rot); break;
        case 8:  matvec_v4_rows<8>(M.trellis, M.wave_gamma, M.wmap, lut, rb0, rb1, cb, x_rot, y_rot); break;
        case 9:  matvec_v4_rows<9>(M.trellis, M.wave_gamma, M.wmap, lut, rb0, rb1, cb, x_rot, y_rot); break;
        case 10: matvec_v4_rows<10>(M.trellis, M.wave_gamma, M.wmap, lut, rb0, rb1, cb, x_rot, y_rot); break;
        default: throw std::runtime_error("majorana1: unsupported v4 tbits");
    }
}

inline void dispatch_v1_rows(const packed_matrix& M, int rb0, int rb1, const float* x_rot, float* y_rot) {
    const int cb = M.n / TILE;
    switch (M.tbits) {
        case 1: matvec_v1_rows<1>(M.trellis, M.wave_gamma, M.wmap, *M.v1_tbl, rb0, rb1, cb, x_rot, y_rot); break;
        case 2: matvec_v1_rows<2>(M.trellis, M.wave_gamma, M.wmap, *M.v1_tbl, rb0, rb1, cb, x_rot, y_rot); break;
        case 3: matvec_v1_rows<3>(M.trellis, M.wave_gamma, M.wmap, *M.v1_tbl, rb0, rb1, cb, x_rot, y_rot); break;
        case 4: matvec_v1_rows<4>(M.trellis, M.wave_gamma, M.wmap, *M.v1_tbl, rb0, rb1, cb, x_rot, y_rot); break;
        default: throw std::runtime_error("majorana1: unsupported v1 K");
    }
}

inline void matvec_fp4(const packed_matrix& M, const float* x, float* y) {
    static constexpr float FP4_LUT[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const auto& e4m3 = fp8_e4m3_lut();
    const float gscale = M.fp4_amax / FP4_DEN;
    const int half_n = M.n / 2;
    const int blk_n = M.n / 16;

    auto mult_at = [&](int r, int c) -> float {
        if (M.fp4_mult_mode == 0) return 1.0f;
        size_t idx = 0;
        if (M.fp4_mult_mode == 1) idx = 0;
        else if (M.fp4_mult_mode == 2) idx = (size_t)r;
        else if (M.fp4_mult_mode == 3) idx = (size_t)c;
        else idx = (size_t)r * M.n + c;
        if (M.fp4_mult_f32) return M.fp4_mult_f32[idx];
        if (M.fp4_mult_f16) return f16_to_f32(M.fp4_mult_f16[idx]);
        if (M.fp4_mult_bf16) return bf16_to_f32(M.fp4_mult_bf16[idx]);
        return 1.0f;
    };

    for (int r = 0; r < M.m; ++r) {
        const uint8_t* crow = M.fp4_codes + (size_t)r * half_n;
        const uint8_t* srow = M.fp4_scales + (size_t)r * blk_n;
        float acc = 0.0f;
        for (int b = 0; b < blk_n; ++b) {
            const float sc = e4m3[srow[b]] * gscale;
            const uint8_t* cb = crow + b * 8;
            const float* xb = x + b * 16;
            float bacc = 0.0f;
            for (int k = 0; k < 8; ++k) {
                const uint8_t byte = cb[k];
                const uint8_t lo = byte & 0x0F;
                const uint8_t hi = (byte >> 4) & 0x0F;
                float v0 = (lo & 8) ? -FP4_LUT[lo & 7] : FP4_LUT[lo & 7];
                float v1 = (hi & 8) ? -FP4_LUT[hi & 7] : FP4_LUT[hi & 7];
                if (M.fp4_mult_mode == 0) {
                    bacc += v0 * xb[2 * k] + v1 * xb[2 * k + 1];
                } else {
                    bacc += v0 * mult_at(r, b * 16 + 2 * k) * xb[2 * k]
                          + v1 * mult_at(r, b * 16 + 2 * k + 1) * xb[2 * k + 1];
                }
            }
            acc += bacc * sc;
        }
        y[r] = acc;
    }
}

inline void matvec_mxfp8(const packed_matrix& M, const float* x, float* y) {
    const auto& e4m3 = fp8_e4m3_lut();
    const int nb = M.n / 32;
    for (int r = 0; r < M.m; ++r) {
        const uint8_t* vrow = M.mx_v + (size_t)r * M.n;
        const uint8_t* srow = M.mx_s + (size_t)r * nb;
        float acc = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const float sc = std::ldexp(1.0f, (int)srow[b] - 127);
            float bacc = 0.0f;
            const uint8_t* vb = vrow + b * 32;
            const float* xb = x + b * 32;
            for (int k = 0; k < 32; ++k) {
                bacc += e4m3[vb[k]] * xb[k];
            }
            acc += bacc * sc;
        }
        y[r] = acc;
    }
}

// Split-phase matvec helpers for fine-grained load-balanced parallel scheduling (e.g., MoE 8 experts on 6 cores)
inline void matvec_prepare_x(const packed_matrix& M, const float* x, float* x_rot) {
    if (M.kind != mat_kind::trellis_v4 && M.kind != mat_kind::trellis_v1) {
        std::memcpy(x_rot, x, (size_t)M.n * sizeof(float));
        return;
    }
    if (M.has_rc) {
        const int cb = M.n / 16;
        for (int b = 0; b < cb; ++b) {
            const float cq = dequant_u8_val(M.c_u8[b], M.c_lo, M.c_hi);
            for (int k = 0; k < 16; ++k) {
                const int i = b * 16 + k;
                x_rot[i] = x[i] * cq * unpack_sign(M.su_bits, i);
            }
        }
    } else {
        for (int i = 0; i < M.n; ++i) x_rot[i] = x[i] * unpack_sign(M.su_bits, i);
    }
    rot_inv_1d_inplace(x_rot, M.n, M.rot_in);
}

inline void matvec_rows_range(const packed_matrix& M, int rb0, int rb1, const float* x_rot, float* y_rot) {
    if (M.kind == mat_kind::trellis_v4) {
        dispatch_v4_rows(M, rb0, rb1, x_rot, y_rot);
    } else if (M.kind == mat_kind::trellis_v1) {
        dispatch_v1_rows(M, rb0, rb1, x_rot, y_rot);
    } else if (rb0 == 0) {
        if (M.kind == mat_kind::fp4) matvec_fp4(M, x_rot, y_rot);
        else if (M.kind == mat_kind::mxfp8) matvec_mxfp8(M, x_rot, y_rot);
    }
}

inline void matvec_finish_y(const packed_matrix& M, float* y) {
    if (M.kind != mat_kind::trellis_v4 && M.kind != mat_kind::trellis_v1) return;
    rot_inv_1d_inplace(y, M.m, M.rot_out);
    const float ws = M.output_scale_fp16 ? round_f16(M.wscale) : M.wscale;
    if (M.has_rc) {
        for (int i = 0; i < M.m; ++i) {
            const float rq = dequant_u8_val(M.r_u8[i], M.r_lo, M.r_hi);
            y[i] *= unpack_sign(M.sv_bits, i) * ws * rq;
        }
    } else {
        for (int i = 0; i < M.m; ++i) y[i] *= unpack_sign(M.sv_bits, i) * ws;
    }
}

// Single-threaded (caller can parallelize across matrices or pass parallel=true for big matrices)
inline void matvec(const packed_matrix& M, const float* x, float* y, bool parallel = false) {
    if (M.kind == mat_kind::fp4) {
        matvec_fp4(M, x, y);
        return;
    }
    if (M.kind == mat_kind::mxfp8) {
        matvec_mxfp8(M, x, y);
        return;
    }

    alignas(64) float x_rot_buf[4096];
    std::vector<float> x_rot_heap;
    float* x_rot = (M.n <= 4096) ? x_rot_buf : (x_rot_heap.resize(M.n), x_rot_heap.data());
    matvec_prepare_x(M, x, x_rot);

    const int rb = M.m / TILE;
    if (parallel && rb >= 16) {
        #pragma omp parallel for schedule(static)
        for (int r = 0; r < rb; ++r) {
            if (M.kind == mat_kind::trellis_v4) dispatch_v4_rows(M, r, r + 1, x_rot, y);
            else dispatch_v1_rows(M, r, r + 1, x_rot, y);
        }
    } else {
        if (M.kind == mat_kind::trellis_v4) dispatch_v4_rows(M, 0, rb, x_rot, y);
        else dispatch_v1_rows(M, 0, rb, x_rot, y);
    }

    matvec_finish_y(M, y);
}

// Load one 16x16 v4 tile directly from BF16 codebook (ZERO FP16->FP32->BF16 conversions!)
template <int TBITS>
M1_FORCEINLINE void load_v4_tile_bf16(const uint16_t* tw, const uint64_t* lut_bf16, __m512bh out[8]) {
    uint16_t qs[64];
    extract_v4_tile_states<TBITS>(tw, qs);
    for (int p = 0; p < 8; ++p) {
        const int b = p * 8;
        out[p] = m1_si512_to_bh512(_mm512_set_epi64(
            (long long)lut_bf16[qs[b + 7]], (long long)lut_bf16[qs[b + 6]],
            (long long)lut_bf16[qs[b + 5]], (long long)lut_bf16[qs[b + 4]],
            (long long)lut_bf16[qs[b + 3]], (long long)lut_bf16[qs[b + 2]],
            (long long)lut_bf16[qs[b + 1]], (long long)lut_bf16[qs[b + 0]]));
    }
}

template <int K>
M1_FORCEINLINE void load_v1_tile_bf16(
    const uint16_t* tw, const v1_bf16_lut& rlut, const v1_pair_extractor<K>& ext, __m512bh out[8]) {
    out[0] = rlut.decode32(ext.template extract_pair<0>(tw));
    out[1] = rlut.decode32(ext.template extract_pair<1>(tw));
    out[2] = rlut.decode32(ext.template extract_pair<2>(tw));
    out[3] = rlut.decode32(ext.template extract_pair<3>(tw));
    out[4] = rlut.decode32(ext.template extract_pair<4>(tw));
    out[5] = rlut.decode32(ext.template extract_pair<5>(tw));
    out[6] = rlut.decode32(ext.template extract_pair<6>(tw));
    out[7] = rlut.decode32(ext.template extract_pair<7>(tw));
}

// Batched matmul: Y[T][m] = X[T][n] @ W^T. For T == 1 calls fast single-token matvec().
// For T > 1: zero weight float conversions (direct BF16 v4/v1 tiles + scale x by wave_gamma) and reused buffers!
inline void matvec_batch(const packed_matrix& M, const float* X, int T, float* Y, bool parallel = true) {
    if (T <= 0) return;
    if (T == 1) {
        matvec(M, X, Y, parallel);
        return;
    }
    if (M.kind == mat_kind::fp4 || M.kind == mat_kind::mxfp8) {
        #pragma omp parallel for schedule(static) if (parallel && T >= 2)
        for (int t = 0; t < T; ++t) {
            matvec(M, X + (size_t)t * M.n, Y + (size_t)t * M.m, false);
        }
        return;
    }

    const int cb = M.n / TILE;
    const int rb = M.m / TILE;

    // Step 1: rotate all T inputs into thread-local reusable buffer (zero heap thrashing!)
    thread_local std::vector<float> X_rot_tl;
    if (X_rot_tl.size() < (size_t)T * M.n) X_rot_tl.resize((size_t)T * M.n);
    float* X_rot = X_rot_tl.data();

    #pragma omp parallel for schedule(static) if (parallel && T >= 4)
    for (int t = 0; t < T; ++t) {
        matvec_prepare_x(M, X + (size_t)t * M.n, X_rot + (size_t)t * M.n);
    }

    // Step 2: tile-reused vdpbf16ps GEMM over row blocks (hoisted dispatch + register accumulators for T==2)
    const uint64_t* v4_bf = M.v4_lut_bf16 ? M.v4_lut_bf16 : M.v4_lut;
    struct alignas(64) zmm_f32 { __m512 v; };

    auto run_v4_rows_t = [&]<int TBITS>(int r0, int r1) {
        if (T == 2) {
            for (int r = r0; r < r1; ++r) {
                __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps(), a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
                __m512 a4 = _mm512_setzero_ps(), a5 = _mm512_setzero_ps(), a6 = _mm512_setzero_ps(), a7 = _mm512_setzero_ps();
                __m512 b0 = _mm512_setzero_ps(), b1 = _mm512_setzero_ps(), b2 = _mm512_setzero_ps(), b3 = _mm512_setzero_ps();
                __m512 b4 = _mm512_setzero_ps(), b5 = _mm512_setzero_ps(), b6 = _mm512_setzero_ps(), b7 = _mm512_setzero_ps();
                const uint16_t* tw = M.trellis + (size_t)r * cb * (4 * TBITS);
                const uint16_t* wm = M.wmap + (size_t)r * cb;
                for (int c = 0; c < cb; ++c, tw += 4 * TBITS) {
                    const __m512 vg = _mm512_set1_ps(f16_to_f32(M.wave_gamma[wm[c]]));
                    __m512bh wt[8];
                    load_v4_tile_bf16<TBITS>(tw, v4_bf, wt);
                    const __m512bh x0_32 = m1_f32_to_bf16_dup(_mm512_mul_ps(_mm512_loadu_ps(X_rot + c * 16), vg));
                    const __m512bh x1_32 = m1_f32_to_bf16_dup(_mm512_mul_ps(_mm512_loadu_ps(X_rot + M.n + c * 16), vg));
                    a0 = _mm512_dpbf16_ps(a0, wt[0], x0_32); b0 = _mm512_dpbf16_ps(b0, wt[0], x1_32);
                    a1 = _mm512_dpbf16_ps(a1, wt[1], x0_32); b1 = _mm512_dpbf16_ps(b1, wt[1], x1_32);
                    a2 = _mm512_dpbf16_ps(a2, wt[2], x0_32); b2 = _mm512_dpbf16_ps(b2, wt[2], x1_32);
                    a3 = _mm512_dpbf16_ps(a3, wt[3], x0_32); b3 = _mm512_dpbf16_ps(b3, wt[3], x1_32);
                    a4 = _mm512_dpbf16_ps(a4, wt[4], x0_32); b4 = _mm512_dpbf16_ps(b4, wt[4], x1_32);
                    a5 = _mm512_dpbf16_ps(a5, wt[5], x0_32); b5 = _mm512_dpbf16_ps(b5, wt[5], x1_32);
                    a6 = _mm512_dpbf16_ps(a6, wt[6], x0_32); b6 = _mm512_dpbf16_ps(b6, wt[6], x1_32);
                    a7 = _mm512_dpbf16_ps(a7, wt[7], x0_32); b7 = _mm512_dpbf16_ps(b7, wt[7], x1_32);
                }
                float* d0 = Y + r * 16;
                float* d1 = Y + M.m + r * 16;
                reduce_pair_rows(a0, d0[0], d0[1]);   reduce_pair_rows(b0, d1[0], d1[1]);
                reduce_pair_rows(a1, d0[2], d0[3]);   reduce_pair_rows(b1, d1[2], d1[3]);
                reduce_pair_rows(a2, d0[4], d0[5]);   reduce_pair_rows(b2, d1[4], d1[5]);
                reduce_pair_rows(a3, d0[6], d0[7]);   reduce_pair_rows(b3, d1[6], d1[7]);
                reduce_pair_rows(a4, d0[8], d0[9]);   reduce_pair_rows(b4, d1[8], d1[9]);
                reduce_pair_rows(a5, d0[10], d0[11]); reduce_pair_rows(b5, d1[10], d1[11]);
                reduce_pair_rows(a6, d0[12], d0[13]); reduce_pair_rows(b6, d1[12], d1[13]);
                reduce_pair_rows(a7, d0[14], d0[15]); reduce_pair_rows(b7, d1[14], d1[15]);
            }
            return;
        }
        thread_local std::vector<zmm_f32> acc_buf;
        if (acc_buf.size() < (size_t)T * 8) acc_buf.resize((size_t)T * 8);
        for (int r = r0; r < r1; ++r) {
            for (size_t i = 0; i < (size_t)T * 8; ++i) acc_buf[i].v = _mm512_setzero_ps();
            const uint16_t* tw = M.trellis + (size_t)r * cb * (4 * TBITS);
            const uint16_t* wm = M.wmap + (size_t)r * cb;
            for (int c = 0; c < cb; ++c, tw += 4 * TBITS) {
                const __m512 vg = _mm512_set1_ps(f16_to_f32(M.wave_gamma[wm[c]]));
                __m512bh wt[8];
                load_v4_tile_bf16<TBITS>(tw, v4_bf, wt);
                for (int t = 0; t < T; ++t) {
                    const __m512bh x32 = m1_f32_to_bf16_dup(_mm512_mul_ps(_mm512_loadu_ps(X_rot + (size_t)t * M.n + c * 16), vg));
                    zmm_f32* at = acc_buf.data() + (size_t)t * 8;
                    at[0].v = _mm512_dpbf16_ps(at[0].v, wt[0], x32);
                    at[1].v = _mm512_dpbf16_ps(at[1].v, wt[1], x32);
                    at[2].v = _mm512_dpbf16_ps(at[2].v, wt[2], x32);
                    at[3].v = _mm512_dpbf16_ps(at[3].v, wt[3], x32);
                    at[4].v = _mm512_dpbf16_ps(at[4].v, wt[4], x32);
                    at[5].v = _mm512_dpbf16_ps(at[5].v, wt[5], x32);
                    at[6].v = _mm512_dpbf16_ps(at[6].v, wt[6], x32);
                    at[7].v = _mm512_dpbf16_ps(at[7].v, wt[7], x32);
                }
            }
            for (int t = 0; t < T; ++t) {
                const zmm_f32* at = acc_buf.data() + (size_t)t * 8;
                float* dst = Y + (size_t)t * M.m + r * 16;
                reduce_pair_rows(at[0].v, dst[0], dst[1]);
                reduce_pair_rows(at[1].v, dst[2], dst[3]);
                reduce_pair_rows(at[2].v, dst[4], dst[5]);
                reduce_pair_rows(at[3].v, dst[6], dst[7]);
                reduce_pair_rows(at[4].v, dst[8], dst[9]);
                reduce_pair_rows(at[5].v, dst[10], dst[11]);
                reduce_pair_rows(at[6].v, dst[12], dst[13]);
                reduce_pair_rows(at[7].v, dst[14], dst[15]);
            }
        }
    };

    auto run_v1_rows_t = [&]<int K>(int r0, int r1) {
        alignas(64) const v1_bf16_lut rlut(*M.v1_tbl);
        const v1_pair_extractor<K> ext;
        thread_local std::vector<zmm_f32> acc_buf;
        if (acc_buf.size() < (size_t)T * 8) acc_buf.resize((size_t)T * 8);
        for (int r = r0; r < r1; ++r) {
            for (size_t i = 0; i < (size_t)T * 8; ++i) acc_buf[i].v = _mm512_setzero_ps();
            const uint16_t* tw = M.trellis + (size_t)r * cb * (16 * K);
            const uint16_t* wm = M.wmap + (size_t)r * cb;
            for (int c = 0; c < cb; ++c, tw += 16 * K) {
                const __m512 vg = _mm512_set1_ps(f16_to_f32(M.wave_gamma[wm[c]]));
                __m512bh wt[8];
                load_v1_tile_bf16<K>(tw, rlut, ext, wt);
                for (int t = 0; t < T; ++t) {
                    const __m512bh x32 = m1_f32_to_bf16_dup(_mm512_mul_ps(_mm512_loadu_ps(X_rot + (size_t)t * M.n + c * 16), vg));
                    zmm_f32* at = acc_buf.data() + (size_t)t * 8;
                    at[0].v = _mm512_dpbf16_ps(at[0].v, wt[0], x32);
                    at[1].v = _mm512_dpbf16_ps(at[1].v, wt[1], x32);
                    at[2].v = _mm512_dpbf16_ps(at[2].v, wt[2], x32);
                    at[3].v = _mm512_dpbf16_ps(at[3].v, wt[3], x32);
                    at[4].v = _mm512_dpbf16_ps(at[4].v, wt[4], x32);
                    at[5].v = _mm512_dpbf16_ps(at[5].v, wt[5], x32);
                    at[6].v = _mm512_dpbf16_ps(at[6].v, wt[6], x32);
                    at[7].v = _mm512_dpbf16_ps(at[7].v, wt[7], x32);
                }
            }
            for (int t = 0; t < T; ++t) {
                const zmm_f32* at = acc_buf.data() + (size_t)t * 8;
                float* dst = Y + (size_t)t * M.m + r * 16;
                reduce_pair_rows(at[0].v, dst[0], dst[1]);
                reduce_pair_rows(at[1].v, dst[2], dst[3]);
                reduce_pair_rows(at[2].v, dst[4], dst[5]);
                reduce_pair_rows(at[3].v, dst[6], dst[7]);
                reduce_pair_rows(at[4].v, dst[8], dst[9]);
                reduce_pair_rows(at[5].v, dst[10], dst[11]);
                reduce_pair_rows(at[6].v, dst[12], dst[13]);
                reduce_pair_rows(at[7].v, dst[14], dst[15]);
            }
        }
    };

    auto run_rows = [&](int r0, int r1) {
        if (M.kind == mat_kind::trellis_v4) {
            switch (M.tbits) {
                case 2:  run_v4_rows_t.template operator()<2>(r0, r1); break;
                case 3:  run_v4_rows_t.template operator()<3>(r0, r1); break;
                case 4:  run_v4_rows_t.template operator()<4>(r0, r1); break;
                case 5:  run_v4_rows_t.template operator()<5>(r0, r1); break;
                case 6:  run_v4_rows_t.template operator()<6>(r0, r1); break;
                case 7:  run_v4_rows_t.template operator()<7>(r0, r1); break;
                case 8:  run_v4_rows_t.template operator()<8>(r0, r1); break;
                case 9:  run_v4_rows_t.template operator()<9>(r0, r1); break;
                case 10: run_v4_rows_t.template operator()<10>(r0, r1); break;
            }
        } else {
            switch (M.tbits) {
                case 1: run_v1_rows_t.template operator()<1>(r0, r1); break;
                case 2: run_v1_rows_t.template operator()<2>(r0, r1); break;
                case 3: run_v1_rows_t.template operator()<3>(r0, r1); break;
                case 4: run_v1_rows_t.template operator()<4>(r0, r1); break;
            }
        }
    };

    if (parallel && rb >= 12) {
        #pragma omp parallel
        {
            const int nth = omp_get_num_threads();
            const int tid = omp_get_thread_num();
            const int r0 = (rb * tid) / nth;
            const int r1 = (rb * (tid + 1)) / nth;
            if (r0 < r1) run_rows(r0, r1);
        }
    } else {
        run_rows(0, rb);
    }

    // Step 3: output rotation + SV * ws [* r_q]
    #pragma omp parallel for schedule(static) if (parallel && T >= 4)
    for (int t = 0; t < T; ++t) {
        matvec_finish_y(M, Y + (size_t)t * M.m);
    }
}

template <int K>
inline void decode_v1_tile_f32(const uint16_t* tw, const v1_reg_lut& rlut, float g, float out[16][16]) {
    const __m512 vg = _mm512_set1_ps(g);
    for (int rr = 0; rr < 16; ++rr) {
        _mm512_store_ps(out[rr], _mm512_mul_ps(rlut.decode16(extract_v1_row_states<K>(tw, rr)), vg));
    }
}

// Decode a full packed_matrix to dense float32 [m, n] (used once at load for tiny spine tensors)
inline void decode_full_f32(const packed_matrix& M, float* out) {
    if (M.kind == mat_kind::mxfp8) {
        const auto& e4m3 = fp8_e4m3_lut();
        const int nb = M.n / 32;
        for (int r = 0; r < M.m; ++r) {
            const uint8_t* vr = M.mx_v + (size_t)r * M.n;
            const uint8_t* sr = M.mx_s + (size_t)r * nb;
            float* dst = out + (size_t)r * M.n;
            for (int b = 0; b < nb; ++b) {
                const float sc = std::ldexp(1.0f, (int)sr[b] - 127);
                for (int k = 0; k < 32; ++k) dst[b * 32 + k] = e4m3[vr[b * 32 + k]] * sc;
            }
        }
        return;
    }
    // Generic trellis full decode: decode tiles -> row-wise rot_in -> col-wise rot_out
    const int rb = M.m / TILE, cb = M.n / TILE;
    const int n_words = (M.kind == mat_kind::trellis_v4) ? (4 * M.tbits) : (16 * M.tbits);
    const std::unique_ptr<v1_reg_lut> rlut_ptr =
        (M.kind == mat_kind::trellis_v1) ? std::make_unique<v1_reg_lut>(*M.v1_tbl) : nullptr;
    for (int r = 0; r < rb; ++r) {
        for (int c = 0; c < cb; ++c) {
            const uint16_t* tw = M.trellis + ((size_t)r * cb + c) * n_words;
            const float g = f16_to_f32(M.wave_gamma[M.wmap[(size_t)r * cb + c]]);
            alignas(64) float wt[16][16];
            if (M.kind == mat_kind::trellis_v1) {
                if (M.tbits == 1) decode_v1_tile_f32<1>(tw, *rlut_ptr, g, wt);
                else if (M.tbits == 2) decode_v1_tile_f32<2>(tw, *rlut_ptr, g, wt);
                else if (M.tbits == 3) decode_v1_tile_f32<3>(tw, *rlut_ptr, g, wt);
                else decode_v1_tile_f32<4>(tw, *rlut_ptr, g, wt);
            }
            for (int rr = 0; rr < 16; ++rr) {
                std::memcpy(out + (size_t)(r * 16 + rr) * M.n + c * 16, wt[rr], 16 * sizeof(float));
            }
        }
    }
    const float ws = M.output_scale_fp16 ? round_f16(M.wscale) : M.wscale;
    for (int r = 0; r < M.m; ++r) {
        float* row = out + (size_t)r * M.n;
        rot_inv_1d_inplace(row, M.n, M.rot_in);
        for (int c = 0; c < M.n; ++c) row[c] *= unpack_sign(M.su_bits, c);
    }
    std::vector<float> col(M.m);
    for (int c = 0; c < M.n; ++c) {
        for (int r = 0; r < M.m; ++r) col[r] = out[(size_t)r * M.n + c];
        rot_inv_1d_inplace(col.data(), M.m, M.rot_out);
        for (int r = 0; r < M.m; ++r) out[(size_t)r * M.n + c] = col[r] * unpack_sign(M.sv_bits, r) * ws;
    }
}

// =============================================================================
// On-the-fly Embed (1 token row) & Unembed (200,058 rows, zero FWHT per row!)
// =============================================================================

struct packed_embed {
    st_file file;
    const uint8_t* signs_bits = nullptr;
    const uint8_t* row_format = nullptr;
    const uint16_t* row_scale = nullptr;
    const uint16_t* pk[5] = {};
    std::vector<uint32_t> row_pos;  // O(1) index into pk[K]
    const v1_table* ne_v1 = nullptr;

    void load(const std::string& path, const codebooks& cb) {
        file.open(path);
        ne_v1 = cb.v1_ne;
        signs_bits = file.expect_ptr<uint8_t>("signs_bits", {"U8"}, {HIDDEN / 8});
        row_format = file.expect_ptr<uint8_t>("row_format", {"U8"}, {VOCAB_SIZE});
        row_scale = file.expect_ptr<uint16_t>("row_scale", {"F16"}, {VOCAB_SIZE});
        row_pos.resize(VOCAB_SIZE);
        uint32_t cnt[5] = {};
        for (int r = 0; r < VOCAB_SIZE; ++r) {
            const uint8_t k = row_format[r];
            if (k < 1 || k > 4) {
                throw std::runtime_error("majorana1: invalid embed row_format " + std::to_string((int)k) +
                                         " at row " + std::to_string(r));
            }
            row_pos[r] = cnt[k]++;
        }
        for (int K = 1; K <= 4; ++K) {
            if (cnt[K] == 0) continue;
            if (!cb.v1_ne_loaded[K]) {
                throw std::runtime_error("majorana1: missing v1.s codebook for K=" + std::to_string(K));
            }
            const std::string key = "pk.k" + std::to_string(K);
            pk[K] = file.expect_ptr<uint16_t>(key, {"I16", "U16"}, {(int64_t)cnt[K] * 9, 16 * K});
        }
    }

    // Decode one embedding row [HIDDEN] in float32
    void decode_row(int token_id, float* out) const {
        const int K = (int)row_format[token_id];
        const uint32_t pos = row_pos[token_id];
        const float sc = f16_to_f32(row_scale[token_id]);
        const uint16_t* base = pk[K] + (size_t)pos * 9 * (16 * K);
        const v1_reg_lut rlut(ne_v1[K]);

        alignas(64) float hat_rot[9][256];
        const __m512 vsc = _mm512_set1_ps(sc);
        for (int blk = 0; blk < 9; ++blk) {
            const uint16_t* tw = base + (size_t)blk * (16 * K);
            for (int r = 0; r < 16; ++r) {
                __m512i q16;
                if (K == 1) q16 = extract_v1_row_states<1>(tw, r);
                else if (K == 2) q16 = extract_v1_row_states<2>(tw, r);
                else if (K == 3) q16 = extract_v1_row_states<3>(tw, r);
                else q16 = extract_v1_row_states<4>(tw, r);
                _mm512_store_ps(hat_rot[blk] + r * 16, _mm512_mul_ps(rlut.decode16(q16), vsc));
            }
        }

        // y[j, d] = sum_i dct9[i][j] * hat_rot[i][d], then FWHT-256 on each j, then * signs_e
        const auto& ht = htables();
        for (int j = 0; j < 9; ++j) {
            float* dst = out + j * 256;
            for (int d = 0; d < 256; d += 16) {
                __m512 acc = _mm512_mul_ps(_mm512_set1_ps(ht.dct9[0][j]), _mm512_load_ps(hat_rot[0] + d));
                for (int i = 1; i < 9; ++i) {
                    acc = _mm512_fmadd_ps(_mm512_set1_ps(ht.dct9[i][j]), _mm512_load_ps(hat_rot[i] + d), acc);
                }
                _mm512_storeu_ps(dst + d, acc);
            }
            fwht_pow2_inplace(dst, 256);
        }
        for (int i = 0; i < HIDDEN; ++i) {
            out[i] *= unpack_sign(signs_bits, i);
        }
    }
};

struct packed_unembed {
    st_file file;
    int rot_blk = 256;
    int n_rows = 200000;
    int hgs_group = 256;
    int hgs_rows = 200058;
    bool has_hgs = false;

    const uint8_t* signs_bits = nullptr;
    const int32_t* active_order = nullptr;
    const uint8_t* k_grp = nullptr;
    const uint16_t* sv_f16 = nullptr;
    const uint16_t* chat_bf16 = nullptr;
    const uint8_t* hgs_u8 = nullptr;
    const uint16_t* hgs_lo = nullptr;
    const uint16_t* hgs_hi = nullptr;

    struct k_bucket {
        int K = 0;
        int n_groups = 0;
        const uint16_t* pk = nullptr;        // [n_groups, 144, 16*K]
        alignas(64) float col_gammas[144];   // clamped >= 1e-7
        std::vector<int32_t> group_ids;      // original g_idx in [0..12499]
    };
    std::vector<k_bucket> buckets;
    std::vector<int32_t> vocab_to_sorted;    // vocab_id -> sorted row r in [0..n_rows), -1 if absent
    std::vector<int32_t> group_to_bidx;      // g -> bucket index in buckets[]
    std::vector<int32_t> group_to_gi;        // g -> index inside bucket.pk
    const v1_table* ne_v1 = nullptr;

    void load(const std::string& path, const codebooks& cb) {
        file.open(path);
        ne_v1 = cb.v1_ne;
        rot_blk = std::stoi(file.meta("rot_blk"));
        n_rows = std::stoi(file.meta("n_rows"));
        if (rot_blk != 256) {
            throw std::runtime_error("majorana1: unembed requires rot_blk == 256");
        }
        if (n_rows <= 0 || n_rows > VOCAB_ACTIVE || (n_rows % 16) != 0) {
            throw std::runtime_error("majorana1: invalid unembed n_rows=" + std::to_string(n_rows));
        }
        const int total_grps = n_rows / 16;
        signs_bits = file.expect_ptr<uint8_t>("signs_bits", {"U8"}, {HIDDEN / 8});
        active_order = file.expect_ptr<int32_t>("active_order", {"I32"}, {n_rows});
        k_grp = file.expect_ptr<uint8_t>("k_grp", {"U8"}, {total_grps});
        sv_f16 = file.expect_ptr<uint16_t>("sv_f16", {"F16"}, {n_rows});
        chat_bf16 = file.expect_ptr<uint16_t>("chat_bf16", {"BF16"}, {VOCAB_ACTIVE - CHAT_START, HIDDEN});
        has_hgs = file.has("hgs_u8");
        if (has_hgs) {
            hgs_group = std::stoi(file.meta("hgs_group"));
            hgs_rows = std::stoi(file.meta("hgs_rows"));
            if (hgs_group != rot_blk || hgs_rows < 0 || hgs_rows > VOCAB_ACTIVE) {
                throw std::runtime_error("majorana1: invalid unembed hgs metadata");
            }
            hgs_u8 = file.expect_ptr<uint8_t>("hgs_u8", {"U8"}, {hgs_rows, 9});
            hgs_lo = file.expect_ptr<uint16_t>("hgs_lo", {"F16"}, {hgs_rows});
            hgs_hi = file.expect_ptr<uint16_t>("hgs_hi", {"F16"}, {hgs_rows});
        }
        vocab_to_sorted.assign(VOCAB_ACTIVE, -1);
        for (int r = 0; r < n_rows; ++r) {
            const int32_t v = active_order[r];
            if (v < 0 || v >= VOCAB_ACTIVE) {
                throw std::runtime_error("majorana1: active_order out of range at row " + std::to_string(r));
            }
            vocab_to_sorted[v] = r;
        }
        int grp_counts[5] = {};
        for (int g = 0; g < total_grps; ++g) {
            const uint8_t kg = k_grp[g];
            if (kg < 1 || kg > 4) {
                throw std::runtime_error("majorana1: k_grp out of range (" + std::to_string((int)kg) +
                                         ") at group " + std::to_string(g));
            }
            grp_counts[kg]++;
        }
        group_to_bidx.assign(total_grps, -1);
        group_to_gi.assign(total_grps, -1);

        buckets.clear();
        for (int K = 1; K <= 4; ++K) {
            if (grp_counts[K] == 0) continue;
            if (!cb.v1_ne_loaded[K]) {
                throw std::runtime_error("majorana1: missing v1.s codebook for K=" + std::to_string(K));
            }
            const int bidx = (int)buckets.size();
            k_bucket b;
            b.K = K;
            b.pk = file.expect_ptr<uint16_t>("pk.k" + std::to_string(K), {"I16", "U16"}, {grp_counts[K], 144, 16 * K});
            const uint16_t* cg = file.expect_ptr<uint16_t>("col_gammas.k" + std::to_string(K), {"F16"}, {144});
            for (int c = 0; c < 144; ++c) {
                b.col_gammas[c] = std::max(f16_to_f32(cg[c]), 1e-7f);
            }
            for (int g = 0; g < total_grps; ++g) {
                if ((int)k_grp[g] == K) {
                    group_to_bidx[g] = bidx;
                    group_to_gi[g] = (int32_t)b.group_ids.size();
                    b.group_ids.push_back(g);
                }
            }
            b.n_groups = (int)b.group_ids.size();
            buckets.push_back(std::move(b));
        }
        for (int g = 0; g < total_grps; ++g) {
            if (group_to_bidx[g] < 0) {
                throw std::runtime_error("majorana1: unassigned unembed group " + std::to_string(g));
            }
        }
    }

    // Decode a single vocabulary row [HIDDEN] in float32 (used by DFlash2 pruned vocab head setup)
    void decode_row(int vocab_id, float* dst) const {
        if (vocab_id >= CHAT_START && vocab_id < VOCAB_ACTIVE) {
            const uint16_t* row = chat_bf16 + (size_t)(vocab_id - CHAT_START) * HIDDEN;
            for (int i = 0; i < HIDDEN; ++i) dst[i] = bf16_to_f32(row[i]);
            return;
        }
        const int r = (vocab_id >= 0 && vocab_id < VOCAB_ACTIVE) ? vocab_to_sorted[vocab_id] : -1;
        if (r < 0) {
            std::memset(dst, 0, HIDDEN * sizeof(float));
            return;
        }
        const int g = r / 16;
        const int rr = r % 16;
        const k_bucket& b = buckets[(size_t)group_to_bidx[g]];
        const int gi = group_to_gi[g];
        const int K = b.K;
        const int n_words = 16 * K;
        const uint16_t* tw_base = b.pk + (size_t)gi * 144 * n_words;
        const v1_reg_lut rlut(ne_v1[K]);

        for (int c = 0; c < 144; ++c) {
            const uint16_t* tw = tw_base + (size_t)c * n_words;
            __m512i q16;
            if (K == 1) q16 = extract_v1_row_states<1>(tw, rr);
            else if (K == 2) q16 = extract_v1_row_states<2>(tw, rr);
            else if (K == 3) q16 = extract_v1_row_states<3>(tw, rr);
            else q16 = extract_v1_row_states<4>(tw, rr);
            const __m512 w16 = _mm512_mul_ps(rlut.decode16(q16), _mm512_set1_ps(b.col_gammas[c]));
            _mm512_storeu_ps(dst + c * 16, w16);
        }
        rot_inv_1d_inplace(dst, HIDDEN, rot_blk);
        const float sv = f16_to_f32(sv_f16[r]);
        if (has_hgs && vocab_id < hgs_rows) {
            const uint8_t* hrow = hgs_u8 + (size_t)vocab_id * 9;
            const float lo = f16_to_f32(hgs_lo[vocab_id]);
            const float hi = f16_to_f32(hgs_hi[vocab_id]);
            const float span = (hi - lo < 1e-12f) ? 0.0f : (hi - lo) * (1.0f / 255.0f);
            for (int blk = 0; blk < 9; ++blk) {
                const float sc = sv * (lo + (float)hrow[blk] * span);
                for (int i = blk * 256; i < (blk + 1) * 256; ++i) {
                    dst[i] *= unpack_sign(signs_bits, i) * sc;
                }
            }
        } else {
            for (int i = 0; i < HIDDEN; ++i) dst[i] *= unpack_sign(signs_bits, i) * sv;
        }
    }

    template <int K, int TB>
    void run_bucket_batch(const k_bucket& b, const uint16_t* x_bf, int T, float* logits) const {
        constexpr int n_words = 16 * K;
        const int ng = b.n_groups;
        const size_t xstride = (size_t)144 * 32;

        #pragma omp parallel
        {
            const v1_bf16_lut rlut(ne_v1[K]);
            const v1_pair_extractor<K> ext;

            #pragma omp for schedule(static)
            for (int gi = 0; gi < ng; ++gi) {
                const int g = b.group_ids[gi];
                const int r0 = g * 16;
                const uint16_t* tw_base = b.pk + (size_t)gi * 144 * n_words;

                int32_t vids[16];
                float sv[16], hlo[16], hspan[16];
                const uint8_t* hrow[16] = {};
                for (int rr = 0; rr < 16; ++rr) {
                    const int r = r0 + rr;
                    const int32_t v = active_order[r];
                    vids[rr] = v;
                    sv[rr] = f16_to_f32(sv_f16[r]);
                    if (has_hgs && v < hgs_rows) {
                        hrow[rr] = hgs_u8 + (size_t)v * 9;
                        hlo[rr] = f16_to_f32(hgs_lo[v]);
                        float hi = f16_to_f32(hgs_hi[v]);
                        hspan[rr] = (hi - hlo[rr] < 1e-12f) ? 0.0f : (hi - hlo[rr]) * (1.0f / 255.0f);
                    } else {
                        hlo[rr] = 1.0f;
                        hspan[rr] = 0.0f;
                    }
                }

                float totals[TB][16] = {};
                for (int blk = 0; blk < 9; ++blk) {
                    __m512 acc[TB][8];
                    for (int t = 0; t < T; ++t)
                        for (int p = 0; p < 8; ++p) acc[t][p] = _mm512_setzero_ps();

                    const uint16_t* tw = tw_base + (size_t)(blk * 16) * n_words;
                    for (int col = 0; col < 16; ++col, tw += n_words) {
                        const __m512bh w0 = rlut.decode32(ext.template extract_pair<0>(tw));
                        const __m512bh w1 = rlut.decode32(ext.template extract_pair<1>(tw));
                        const __m512bh w2 = rlut.decode32(ext.template extract_pair<2>(tw));
                        const __m512bh w3 = rlut.decode32(ext.template extract_pair<3>(tw));
                        const __m512bh w4 = rlut.decode32(ext.template extract_pair<4>(tw));
                        const __m512bh w5 = rlut.decode32(ext.template extract_pair<5>(tw));
                        const __m512bh w6 = rlut.decode32(ext.template extract_pair<6>(tw));
                        const __m512bh w7 = rlut.decode32(ext.template extract_pair<7>(tw));
                        const uint16_t* xcol = x_bf + (size_t)(blk * 16 + col) * 32;
                        for (int t = 0; t < T; ++t) {
                            const __m512bh x32 = m1_si512_to_bh512(_mm512_loadu_si512(xcol + (size_t)t * xstride));
                            acc[t][0] = _mm512_dpbf16_ps(acc[t][0], w0, x32);
                            acc[t][1] = _mm512_dpbf16_ps(acc[t][1], w1, x32);
                            acc[t][2] = _mm512_dpbf16_ps(acc[t][2], w2, x32);
                            acc[t][3] = _mm512_dpbf16_ps(acc[t][3], w3, x32);
                            acc[t][4] = _mm512_dpbf16_ps(acc[t][4], w4, x32);
                            acc[t][5] = _mm512_dpbf16_ps(acc[t][5], w5, x32);
                            acc[t][6] = _mm512_dpbf16_ps(acc[t][6], w6, x32);
                            acc[t][7] = _mm512_dpbf16_ps(acc[t][7], w7, x32);
                        }
                    }
                    float gqs[16];
                    for (int rr = 0; rr < 16; ++rr) {
                        gqs[rr] = hrow[rr] ? (hlo[rr] + (float)hrow[rr][blk] * hspan[rr]) : 1.0f;
                    }
                    for (int t = 0; t < T; ++t) {
                        float dots[16];
                        reduce_pair_rows(acc[t][0], dots[0], dots[1]);
                        reduce_pair_rows(acc[t][1], dots[2], dots[3]);
                        reduce_pair_rows(acc[t][2], dots[4], dots[5]);
                        reduce_pair_rows(acc[t][3], dots[6], dots[7]);
                        reduce_pair_rows(acc[t][4], dots[8], dots[9]);
                        reduce_pair_rows(acc[t][5], dots[10], dots[11]);
                        reduce_pair_rows(acc[t][6], dots[12], dots[13]);
                        reduce_pair_rows(acc[t][7], dots[14], dots[15]);
                        for (int rr = 0; rr < 16; ++rr) totals[t][rr] += dots[rr] * gqs[rr];
                    }
                }
                for (int t = 0; t < T; ++t) {
                    float* lrow = logits + (size_t)t * VOCAB_ACTIVE;
                    for (int rr = 0; rr < 16; ++rr) lrow[vids[rr]] = totals[t][rr] * sv[rr];
                }
            }
        }
    }

    // Batched raw logits[T][VOCAB_ACTIVE] = W_head @ X[T] — streams 139 MB ONCE for up to 8 tokens!
    void matvec_raw_batch(const float* X, int T, float* logits) const {
        if (T <= 0) return;
        if (T == 1) {
            matvec_raw(X, logits);
            return;
        }
        for (int t0 = 0; t0 < T; t0 += 8) {
            const int nt = std::min(8, T - t0);
            alignas(64) float x_rot[8][HIDDEN];
            for (int t = 0; t < nt; ++t) {
                const float* xt = X + (size_t)(t0 + t) * HIDDEN;
                for (int i = 0; i < HIDDEN; ++i) x_rot[t][i] = xt[i] * unpack_sign(signs_bits, i);
                rot_inv_1d_inplace(x_rot[t], HIDDEN, rot_blk);
            }
            alignas(64) uint16_t x_bf[8 * 144 * 32];
            for (const auto& b : buckets) {
                for (int t = 0; t < nt; ++t) {
                    uint16_t* dst = x_bf + (size_t)t * 144 * 32;
                    for (int c = 0; c < 144; ++c) {
                        const __m512 g = _mm512_set1_ps(b.col_gammas[c]);
                        const __m256i x16 = m1_bh256_to_si256(_mm512_cvtneps_pbh(_mm512_mul_ps(_mm512_load_ps(x_rot[t] + c * 16), g)));
                        _mm512_storeu_si512(dst + c * 32, _mm512_inserti64x4(_mm512_castsi256_si512(x16), x16, 1));
                    }
                }
                float* ldst = logits + (size_t)t0 * VOCAB_ACTIVE;
                if (b.K == 1) run_bucket_batch<1, 8>(b, x_bf, nt, ldst);
                else if (b.K == 2) run_bucket_batch<2, 8>(b, x_bf, nt, ldst);
                else if (b.K == 3) run_bucket_batch<3, 8>(b, x_bf, nt, ldst);
                else run_bucket_batch<4, 8>(b, x_bf, nt, ldst);
            }
            for (int t = 0; t < nt; ++t) {
                const float* xt = X + (size_t)(t0 + t) * HIDDEN;
                float* lrow = logits + (size_t)(t0 + t) * VOCAB_ACTIVE;
                for (int r = 0; r < VOCAB_ACTIVE - CHAT_START; ++r) {
                    const uint16_t* row = chat_bf16 + (size_t)r * HIDDEN;
                    __m512 acc = _mm512_setzero_ps();
                    for (int i = 0; i < HIDDEN; i += 16) {
                        __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row + i));
                        __m512 w = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(v), 16));
                        acc = _mm512_fmadd_ps(w, _mm512_loadu_ps(xt + i), acc);
                    }
                    lrow[CHAT_START + r] = _mm512_reduce_add_ps(acc);
                }
            }
        }
    }

    template <int K>
    void run_bucket(const k_bucket& b, const float* x_rot_scaled, float* logits) const {
        constexpr int n_words = 16 * K;
        // Pre-convert x_rot_scaled[2304] -> duplicated BF16 pairs [144][32] once per bucket (9 KB in L1!)
        alignas(64) uint16_t x_bf[144][32];
        for (int c = 0; c < 144; ++c) {
            const __m256i x16 = m1_bh256_to_si256(_mm512_cvtneps_pbh(_mm512_loadu_ps(x_rot_scaled + c * 16)));
            const __m512i x32 = _mm512_inserti64x4(_mm512_castsi256_si512(x16), x16, 1);
            _mm512_store_si512(x_bf[c], x32);
        }

        const int ng = b.n_groups;

        #pragma omp parallel
        {
            const v1_bf16_lut rlut(ne_v1[K]);
            const v1_pair_extractor<K> ext;

            #pragma omp for schedule(static)
            for (int gi = 0; gi < ng; ++gi) {
                const int g = b.group_ids[gi];
                const int r0 = g * 16;
                const uint16_t* tw_base = b.pk + (size_t)gi * 144 * n_words;

                int32_t vids[16];
                float sv[16], hlo[16], hspan[16], totals[16] = {};
                const uint8_t* hrow[16] = {};
                for (int rr = 0; rr < 16; ++rr) {
                    const int r = r0 + rr;
                    const int32_t v = active_order[r];
                    vids[rr] = v;
                    sv[rr] = f16_to_f32(sv_f16[r]);
                    if (has_hgs && v < hgs_rows) {
                        hrow[rr] = hgs_u8 + (size_t)v * 9;
                        hlo[rr] = f16_to_f32(hgs_lo[v]);
                        float hi = f16_to_f32(hgs_hi[v]);
                        hspan[rr] = (hi - hlo[rr] < 1e-12f) ? 0.0f : (hi - hlo[rr]) * (1.0f / 255.0f);
                    } else {
                        hlo[rr] = 1.0f;
                        hspan[rr] = 0.0f;
                    }
                }

                for (int blk = 0; blk < 9; ++blk) {
                    __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
                    __m512 acc2 = _mm512_setzero_ps(), acc3 = _mm512_setzero_ps();
                    __m512 acc4 = _mm512_setzero_ps(), acc5 = _mm512_setzero_ps();
                    __m512 acc6 = _mm512_setzero_ps(), acc7 = _mm512_setzero_ps();

                    const uint16_t* tw = tw_base + (size_t)(blk * 16) * n_words;
                    for (int t = 0; t < 16; ++t, tw += n_words) {
                        const __m512bh x32 = m1_si512_to_bh512(_mm512_load_si512(x_bf[blk * 16 + t]));
                        acc0 = _mm512_dpbf16_ps(acc0, rlut.decode32(ext.template extract_pair<0>(tw)), x32);
                        acc1 = _mm512_dpbf16_ps(acc1, rlut.decode32(ext.template extract_pair<1>(tw)), x32);
                        acc2 = _mm512_dpbf16_ps(acc2, rlut.decode32(ext.template extract_pair<2>(tw)), x32);
                        acc3 = _mm512_dpbf16_ps(acc3, rlut.decode32(ext.template extract_pair<3>(tw)), x32);
                        acc4 = _mm512_dpbf16_ps(acc4, rlut.decode32(ext.template extract_pair<4>(tw)), x32);
                        acc5 = _mm512_dpbf16_ps(acc5, rlut.decode32(ext.template extract_pair<5>(tw)), x32);
                        acc6 = _mm512_dpbf16_ps(acc6, rlut.decode32(ext.template extract_pair<6>(tw)), x32);
                        acc7 = _mm512_dpbf16_ps(acc7, rlut.decode32(ext.template extract_pair<7>(tw)), x32);
                    }
                    float dots[16];
                    reduce_pair_rows(acc0, dots[0], dots[1]);
                    reduce_pair_rows(acc1, dots[2], dots[3]);
                    reduce_pair_rows(acc2, dots[4], dots[5]);
                    reduce_pair_rows(acc3, dots[6], dots[7]);
                    reduce_pair_rows(acc4, dots[8], dots[9]);
                    reduce_pair_rows(acc5, dots[10], dots[11]);
                    reduce_pair_rows(acc6, dots[12], dots[13]);
                    reduce_pair_rows(acc7, dots[14], dots[15]);
                    for (int rr = 0; rr < 16; ++rr) {
                        const float gq = hrow[rr] ? (hlo[rr] + (float)hrow[rr][blk] * hspan[rr]) : 1.0f;
                        totals[rr] += dots[rr] * gq;
                    }
                }

                for (int rr = 0; rr < 16; ++rr) {
                    logits[vids[rr]] = totals[rr] * sv[rr];
                }
            }
        }
    }

    // Raw logits[VOCAB_ACTIVE] = W_head @ x (no softcap)
    void matvec_raw(const float* x, float* logits) const {
        alignas(64) float x_rot[HIDDEN];
        for (int i = 0; i < HIDDEN; ++i) x_rot[i] = x[i] * unpack_sign(signs_bits, i);
        rot_inv_1d_inplace(x_rot, HIDDEN, rot_blk);

        alignas(64) float x_rot_k[HIDDEN];
        for (const auto& b : buckets) {
            for (int c = 0; c < 144; ++c) {
                const __m512 g = _mm512_set1_ps(b.col_gammas[c]);
                _mm512_store_ps(x_rot_k + c * 16, _mm512_mul_ps(_mm512_load_ps(x_rot + c * 16), g));
            }
            if (b.K == 1) run_bucket<1>(b, x_rot_k, logits);
            else if (b.K == 2) run_bucket<2>(b, x_rot_k, logits);
            else if (b.K == 3) run_bucket<3>(b, x_rot_k, logits);
            else run_bucket<4>(b, x_rot_k, logits);
        }

        // Chat tokens [200000..200058) from chat_bf16 (unscaled by hgs_u8)
        for (int r = 0; r < VOCAB_ACTIVE - CHAT_START; ++r) {
            const uint16_t* row = chat_bf16 + (size_t)r * HIDDEN;
            __m512 acc = _mm512_setzero_ps();
            for (int i = 0; i < HIDDEN; i += 16) {
                __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row + i));
                __m512 w = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(v), 16));
                acc = _mm512_fmadd_ps(w, _mm512_loadu_ps(x + i), acc);
            }
            logits[CHAT_START + r] = _mm512_reduce_add_ps(acc);
        }
    }
};

// =============================================================================
// Layer expert loader (L00..L23.safetensors)
// =============================================================================

struct packed_expert_layer {
    st_file file;
    packed_matrix gate[NEXP];
    packed_matrix up[NEXP];
    packed_matrix down[NEXP];

    void load(const std::string& path, const codebooks& cb) {
        file.open(path);
        const auto rot_blocks = nlohmann::json::parse(file.meta("rot_blocks"));
        const auto groups = nlohmann::json::parse(file.meta("groups"));

        static const std::map<std::string, int> v4_tbits = {
            {"v4_050", 2}, {"v4_075", 3}, {"v4_100", 4}, {"v4_125", 5},
            {"v4_150", 6}, {"v4_175", 7}, {"v4_200", 8}, {"v4_225", 9}, {"v4_250", 10},
        };
        static const std::map<std::string, int> v1_k = {
            {"v1_100", 1}, {"v1_200", 2}, {"v1_300", 3}, {"v1_400", 4},
        };

        for (const auto& gspec : groups) {
            const std::string proj = gspec.at("proj").get<std::string>();
            if (proj != "gate" && proj != "up" && proj != "down") {
                throw std::runtime_error("majorana1: invalid expert proj " + proj);
            }
            const std::string code = gspec.at("code").get<std::string>();
            const bool is_v4 = v4_tbits.count(code) != 0;
            if (!is_v4 && v1_k.count(code) == 0) {
                throw std::runtime_error("majorana1: unknown expert code " + code);
            }
            const int tb = is_v4 ? v4_tbits.at(code) : v1_k.at(code);
            if (is_v4) {
                if (!cb.v4_f16[tb] || !cb.v4_bf16[tb]) {
                    throw std::runtime_error("majorana1: missing v4 codebook for tbits=" + std::to_string(tb));
                }
            } else if (!cb.v1_exp_loaded[tb]) {
                throw std::runtime_error("majorana1: missing v1.e codebook for K=" + std::to_string(tb));
            }

            const std::string pfx = proj + "." + code;
            const int m = (proj == "down") ? HIDDEN : INTER;
            const int n = (proj == "down") ? INTER : HIDDEN;
            const int rin = rot_blocks.at(proj).at(0).get<int>();
            const int rout = rot_blocks.at(proj).at(1).get<int>();
            validate_rot_block(n, rin, pfx + " rot_in");
            validate_rot_block(m, rout, pfx + " rot_out");
            const int rb = m / TILE;
            const int cb_tiles = n / TILE;
            const int n_tiles = rb * cb_tiles;
            const int n_words = is_v4 ? (4 * tb) : (16 * tb);
            const auto& wmap_vec = get_wave_map(rb, cb_tiles);

            const auto& eids_t = file.expect_rank(pfx + ".e_ids", {"U8"}, 1);
            const int64_t B64 = eids_t.shape[0];
            if (B64 <= 0 || B64 > NEXP) {
                throw std::runtime_error("majorana1: invalid e_ids batch size in " + pfx);
            }
            const int B = (int)B64;
            const uint8_t* eids = reinterpret_cast<const uint8_t*>(eids_t.data);

            const auto& tr_t = file.expect(pfx + ".trellis", {"I16", "U16"}, {B, n_tiles, n_words});
            const size_t tr_stride = (size_t)n_tiles * (size_t)n_words;
            const uint16_t* tr_base = reinterpret_cast<const uint16_t*>(tr_t.data);

            const auto& wg_t = file.expect(pfx + ".wave_gamma", {"F16"}, {B, rb + cb_tiles});
            const size_t wg_stride = (size_t)(rb + cb_tiles);
            const uint16_t* wg_base = reinterpret_cast<const uint16_t*>(wg_t.data);

            const float* ws_base = file.expect_ptr<float>(pfx + ".wscale", {"F32"}, {B});
            const auto& su_t = file.expect(pfx + ".su_bits", {"U8"}, {B, n / 8});
            const size_t su_stride = (size_t)(n / 8);
            const uint8_t* su_base = reinterpret_cast<const uint8_t*>(su_t.data);

            const auto& sv_t = file.expect(pfx + ".sv_bits", {"U8"}, {B, m / 8});
            const size_t sv_stride = (size_t)(m / 8);
            const uint8_t* sv_base = reinterpret_cast<const uint8_t*>(sv_t.data);

            packed_matrix* dst_arr = (proj == "gate") ? gate : (proj == "up" ? up : down);

            for (int i = 0; i < B; ++i) {
                const int e = (int)eids[i];
                if (e < 0 || e >= NEXP) {
                    throw std::runtime_error("majorana1: expert id out of range (" + std::to_string(e) + ") in " + pfx);
                }
                packed_matrix& M = dst_arr[e];
                M.kind = is_v4 ? mat_kind::trellis_v4 : mat_kind::trellis_v1;
                M.m = m;
                M.n = n;
                M.rot_in = rin;
                M.rot_out = rout;
                M.tbits = tb;
                M.output_scale_fp16 = false;
                M.trellis = tr_base + (size_t)i * tr_stride;
                M.wave_gamma = wg_base + (size_t)i * wg_stride;
                M.wmap = wmap_vec.data();
                M.su_bits = su_base + (size_t)i * su_stride;
                M.sv_bits = sv_base + (size_t)i * sv_stride;
                M.wscale = ws_base[i];
                if (is_v4) { M.v4_lut = cb.v4_f16[tb]; M.v4_lut_bf16 = cb.v4_bf16[tb]; }
                else M.v1_tbl = &cb.v1_exp[tb];
            }
        }

        const auto fp4s = nlohmann::json::parse(file.meta_or("fp4", "[]"));
        for (const auto& fp4 : fp4s) {
            const std::string proj = fp4.at("proj").get<std::string>();
            if (proj != "gate" && proj != "up" && proj != "down") {
                throw std::runtime_error("majorana1: invalid fp4 proj " + proj);
            }
            const int e = fp4.at("e").get<int>();
            if (e < 0 || e >= NEXP) {
                throw std::runtime_error("majorana1: fp4 expert id out of range: " + std::to_string(e));
            }
            const std::string pfx = "fp4." + proj + "." + std::to_string(e);
            const int m = (proj == "down") ? HIDDEN : INTER;
            const int n = (proj == "down") ? INTER : HIDDEN;
            packed_matrix& M = (proj == "gate") ? gate[e] : (proj == "up" ? up[e] : down[e]);
            M = packed_matrix{};
            M.kind = mat_kind::fp4;
            M.m = m;
            M.n = n;
            M.fp4_codes = file.expect_ptr<uint8_t>(pfx + ".codes", {"U8"}, {m, n / 2});
            M.fp4_scales = file.expect_ptr<uint8_t>(pfx + ".scales", {"F8_E4M3", "U8"}, {m, n / 16});
            M.fp4_amax = reinterpret_cast<const float*>(file.expect_scalar(pfx + ".amax", {"F32"}).data)[0];
            if (file.has(pfx + ".mult")) {
                const auto& mt = file.find(pfx + ".mult");
                if (mt.dtype == "F32") M.fp4_mult_f32 = reinterpret_cast<const float*>(mt.data);
                else if (mt.dtype == "F16") M.fp4_mult_f16 = reinterpret_cast<const uint16_t*>(mt.data);
                else if (mt.dtype == "BF16") M.fp4_mult_bf16 = reinterpret_cast<const uint16_t*>(mt.data);
                else throw std::runtime_error("majorana1: unsupported fp4 mult dtype " + mt.dtype);
                const size_t numel = st_file::checked_numel(mt.shape, pfx + ".mult", path);
                if (numel == 1) M.fp4_mult_mode = 1;
                else if (mt.shape.size() == 2 && mt.shape[0] == m && mt.shape[1] == 1) M.fp4_mult_mode = 2;
                else if (mt.shape.size() == 2 && mt.shape[0] == 1 && mt.shape[1] == n) M.fp4_mult_mode = 3;
                else if (mt.shape.size() == 1 && mt.shape[0] == m) M.fp4_mult_mode = 2;
                else if (mt.shape.size() == 1 && mt.shape[0] == n) M.fp4_mult_mode = 3;
                else if (mt.shape.size() == 2 && mt.shape[0] == m && mt.shape[1] == n) M.fp4_mult_mode = 4;
                else throw std::runtime_error("majorana1: unexpected fp4 mult shape for " + pfx);
            }
        }

        for (int e = 0; e < NEXP; ++e) {
            if (gate[e].kind == mat_kind::none || up[e].kind == mat_kind::none || down[e].kind == mat_kind::none) {
                throw std::runtime_error("majorana1: missing expert " + std::to_string(e) + " in " + path);
            }
        }
    }
};

// Load a single entry from attn.safetensors or spine.safetensors
inline packed_matrix make_ne_trellis_matrix(
    const st_file& f, const nlohmann::json& spec, const codebooks& cb, bool allow_rc,
    int expected_m = 0, int expected_n = 0) {
    if (!cb.v1_ne_loaded[4]) {
        throw std::runtime_error("majorana1: missing v1.s codebook for K=4");
    }
    const std::string pfx = spec.at("pfx").get<std::string>();
    packed_matrix M;
    M.kind = mat_kind::trellis_v1;
    M.m = spec.at("m").get<int>();
    M.n = spec.at("n").get<int>();
    if (M.m < TILE || M.n < TILE || (M.m % TILE) != 0 || (M.n % TILE) != 0) {
        throw std::runtime_error("majorana1: invalid NE trellis dims in " + pfx);
    }
    if ((expected_m > 0 && M.m != expected_m) || (expected_n > 0 && M.n != expected_n)) {
        throw std::runtime_error("majorana1: unexpected NE trellis shape in " + pfx);
    }
    M.rot_in = spec.at("rot_in").get<int>();
    M.rot_out = spec.at("rot_out").get<int>();
    validate_rot_block(M.n, M.rot_in, pfx + " rot_in");
    validate_rot_block(M.m, M.rot_out, pfx + " rot_out");
    M.tbits = 4;
    M.output_scale_fp16 = true;
    const int rb = M.m / TILE;
    const int cb_tiles = M.n / TILE;
    const int n_tiles = rb * cb_tiles;
    auto expect_1d_or_b1 = [&](const std::string& key, std::initializer_list<const char*> dtypes,
                               const std::vector<int64_t>& s1, const std::vector<int64_t>& s2) {
        const auto& t = f.find(key);
        return (t.shape.size() == s1.size()) ? f.expect(key, dtypes, s1).data : f.expect(key, dtypes, s2).data;
    };
    M.trellis = reinterpret_cast<const uint16_t*>(expect_1d_or_b1(
        pfx + ".trellis", {"I16", "U16"}, {1, n_tiles, 64}, {n_tiles, 64}));
    M.wave_gamma = reinterpret_cast<const uint16_t*>(expect_1d_or_b1(
        pfx + ".wave_gamma", {"F16"}, {1, rb + cb_tiles}, {rb + cb_tiles}));
    M.wmap = get_wave_map(rb, cb_tiles).data();
    M.su_bits = expect_1d_or_b1(pfx + ".su_bits", {"U8"}, {1, M.n / 8}, {M.n / 8});
    M.sv_bits = expect_1d_or_b1(pfx + ".sv_bits", {"U8"}, {1, M.m / 8}, {M.m / 8});
    M.wscale = reinterpret_cast<const float*>(f.expect_scalar(pfx + ".wscale", {"F32"}).data)[0];
    M.v1_tbl = &cb.v1_ne[4];
    if (allow_rc && spec.value("has_rc", false)) {
        M.has_rc = true;
        M.r_u8 = f.expect_ptr<uint8_t>(pfx + ".r_u8", {"U8"}, {M.m});
        M.r_lo = f16_to_f32(reinterpret_cast<const uint16_t*>(f.expect_scalar(pfx + ".r_lo", {"F16"}).data)[0]);
        M.r_hi = f16_to_f32(reinterpret_cast<const uint16_t*>(f.expect_scalar(pfx + ".r_hi", {"F16"}).data)[0]);
        M.c_u8 = f.expect_ptr<uint8_t>(pfx + ".c_u8", {"U8"}, {M.n / 16});
        M.c_lo = f16_to_f32(reinterpret_cast<const uint16_t*>(f.expect_scalar(pfx + ".c_lo", {"F16"}).data)[0]);
        M.c_hi = f16_to_f32(reinterpret_cast<const uint16_t*>(f.expect_scalar(pfx + ".c_hi", {"F16"}).data)[0]);
    }
    return M;
}

inline packed_matrix make_mxfp8_matrix(
    const st_file& f, const std::string& pfx, int expected_m = 0, int expected_n = 0) {
    const auto& vt = f.expect_rank(pfx + ".v", {"F8_E4M3", "U8"}, 2);
    packed_matrix M;
    M.kind = mat_kind::mxfp8;
    M.m = (int)vt.shape[0];
    M.n = (int)vt.shape[1];
    if (M.m <= 0 || M.n <= 0 || (M.n % 32) != 0) {
        throw std::runtime_error("majorana1: invalid MXFP8 dims in " + pfx);
    }
    if ((expected_m > 0 && M.m != expected_m) || (expected_n > 0 && M.n != expected_n)) {
        throw std::runtime_error("majorana1: unexpected MXFP8 shape in " + pfx);
    }
    M.mx_v = reinterpret_cast<const uint8_t*>(vt.data);
    M.mx_s = f.expect_ptr<uint8_t>(pfx + ".s", {"U8"}, {M.m, M.n / 32});
    return M;
}

}  // namespace majorana1
