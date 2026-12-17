// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#pragma once
/// \file eg2_host.hpp
/// \brief host side of the embedding_gemma2 pass: AVX-512 bf16 rows, norms, q / k norm + RoPE, the bidirectional
///        attention, the stage profile (EMBEDDING_GEMMA2_PROFILE=1) and the weight loaders
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>
#include <immintrin.h>
#include <omp.h>
#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#endif
#include "typedef.hpp"
#include "buffer.hpp"
#include "tensor_utils/safe_tensors.hpp"

namespace eg2_host {

inline uint16_t* u16p(bf16* p) { return reinterpret_cast<uint16_t*>(p); }
inline const uint16_t* u16p(const bf16* p) { return reinterpret_cast<const uint16_t*>(p); }
inline const uint8_t* u8p(const bf16* p) { return reinterpret_cast<const uint8_t*>(p); }   // act 6 y: bfp16 x bytes

inline float bf2f(uint16_t b) {
    const uint32_t u = (uint32_t)b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

/// threads for the host stages: one per physical core; FLM_PREFILL_THREADS overrides
inline int host_threads() {
    static const int nt = [] {
        int n = omp_get_max_threads();
        const int cores = (int)std::thread::hardware_concurrency() / 2;
        if (cores > 0 && n > cores) n = cores;
        if (const char* env = std::getenv("FLM_PREFILL_THREADS")) {
            const int v = std::atoi(env);
            if (v > 0) n = v;
        }
        return n < 1 ? 1 : n;
    }();
    return nt;
}

/// for one pass, the host stages' worker thread i on physical core i (both of its hardware threads), then back to
/// the caller's affinity. Left to the scheduler, two of them often share a core while another core idles: the
/// 2048-token text pass is 3.5 ms faster pinned. The calling thread stays free: a thread it creates (a larger
/// team's) takes its affinity. Linux only; EMBEDDING_GEMMA2_PIN=0 turns it off.
class pin_threads {
#if defined(__linux__)
    cpu_set_t saved_;
    int nt_ = 0;

    /// the online CPUs of each physical core, the cores by their first CPU (read once)
    static const std::vector<cpu_set_t>& topology() {
        static const std::vector<cpu_set_t> t = [] {
            std::vector<std::pair<long, cpu_set_t>> by_core;   // (package << 20 | core id, its CPUs)
            for (int c = 0; c < CPU_SETSIZE; c++) {
                long id[2] = {-1, -1};
                const char* names[2] = {"physical_package_id", "core_id"};
                for (int k = 0; k < 2; k++) {
                    const std::string p = "/sys/devices/system/cpu/cpu" + std::to_string(c) + "/topology/" + names[k];
                    if (FILE* f = std::fopen(p.c_str(), "r")) {
                        if (std::fscanf(f, "%ld", &id[k]) != 1) id[k] = -1;
                        std::fclose(f);
                    }
                }
                if (id[0] < 0 || id[1] < 0) continue;
                const long key = id[0] << 20 | id[1];
                auto it = std::find_if(by_core.begin(), by_core.end(), [&](const auto& e) { return e.first == key; });
                if (it == by_core.end()) {
                    by_core.emplace_back(key, cpu_set_t{});
                    CPU_ZERO(&by_core.back().second);
                    it = by_core.end() - 1;
                }
                CPU_SET(c, &it->second);
            }
            std::vector<cpu_set_t> out;
            for (auto& e : by_core) out.push_back(e.second);
            return out;
        }();
        return t;
    }

public:
    explicit pin_threads(int nt) {
        static const bool on = [] {
            const char* e = std::getenv("EMBEDDING_GEMMA2_PIN");
            return !e || e[0] != '0';
        }();
        if (!on || nt < 2 || pthread_getaffinity_np(pthread_self(), sizeof(saved_), &saved_) != 0) return;
        std::vector<cpu_set_t> cs;   // the cores the caller may run on
        for (const cpu_set_t& c : topology()) {
            cpu_set_t m;
            CPU_AND(&m, &c, &saved_);
            if (CPU_COUNT(&m)) cs.push_back(m);
        }
        if (cs.size() < 2) return;
        nt_ = nt;
        #pragma omp parallel num_threads(nt)
        if (const int i = omp_get_thread_num()) pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &cs[i % cs.size()]);
    }
    ~pin_threads() {
        if (!nt_) return;
        #pragma omp parallel num_threads(nt_)
        if (omp_get_thread_num()) pthread_setaffinity_np(pthread_self(), sizeof(saved_), &saved_);
    }
#else
public:
    explicit pin_threads(int) {}
#endif
    pin_threads(const pin_threads&) = delete;
    pin_threads& operator=(const pin_threads&) = delete;
};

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
inline uint16_t f2bf(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return (uint16_t)((u + 0x7FFF + ((u >> 16) & 1)) >> 16);
}
/// e^x of 16 lanes (x >= -87: exact 0 below is not needed here), 2^f by its degree-6 Taylor series, ~1e-7 relative
inline __m512 exp512(__m512 x) {
    const __m512 t = _mm512_mul_ps(_mm512_max_ps(x, _mm512_set1_ps(-87.0f)), _mm512_set1_ps(1.44269504088896341f));
    const __m512 n = _mm512_roundscale_ps(t, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m512 f = _mm512_sub_ps(t, n);
    __m512 p = _mm512_set1_ps(1.5403530e-4f);
    p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(1.3333558e-3f));
    p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(9.6181291e-3f));
    p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(5.5504109e-2f));
    p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(2.4022651e-1f));
    p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(6.9314718e-1f));
    p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(1.0f));
    return _mm512_scalef_ps(p, n);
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
inline float dot_f32(const float* a, const float* b, int n) {
    __m512 s = _mm512_setzero_ps();
    for (int i = 0; i < n; i += 16) s = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), s);
    return _mm512_reduce_add_ps(s);
}
/// y = bf16(w * x * rsqrt(mean(x^2) + eps)), x fp32
inline void norm_f32_to_bf(uint16_t* y, const float* x, const float* w, int n, float eps) {
    const __m512 r = _mm512_set1_ps(1.0f / std::sqrt(sum_sq_f32(x, n) / (float)n + eps));
    for (int i = 0; i < n; i += 16)
        st_bf(y + i, _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(x + i), r), _mm512_loadu_ps(w + i)));
}
/// y = w * x * rsqrt(mean(x^2) + eps), x bf16 times `scale`, bf16 out (rms of scale x)
inline void norm_bf_to_bf(uint16_t* y, const uint16_t* x, float scale, const float* w, int n, float eps) {
    const float ss = sum_sq_bf(x, n) * scale * scale;
    const __m512 r = _mm512_set1_ps(scale / std::sqrt(ss / (float)n + eps));
    for (int i = 0; i < n; i += 16) st_bf(y + i, _mm512_mul_ps(_mm512_mul_ps(ld_bf(x + i), r), _mm512_loadu_ps(w + i)));
}
/// x += w * y * rsqrt(mean(y^2) + eps), y bf16
inline void add_norm_bf(float* x, const uint16_t* y, const float* w, int n, float eps) {
    const __m512 r = _mm512_set1_ps(1.0f / std::sqrt(sum_sq_bf(y, n) / (float)n + eps));
    for (int i = 0; i < n; i += 16)
        _mm512_storeu_ps(x + i, _mm512_fmadd_ps(_mm512_mul_ps(ld_bf(y + i), r), _mm512_loadu_ps(w + i), _mm512_loadu_ps(x + i)));
}

/// one head of dh: rmsnorm (weight w, nullptr: none), then with cs / sn ([dh / 2], nullptr: none) RoPE rotate-half
/// on pairs (i, i + dh / 2); x bf16, y fp32
inline void norm_rope_head(float* y, const uint16_t* x, const float* w, const float* cs, const float* sn, int dh, float eps) {
    const __m512 r = _mm512_set1_ps(1.0f / std::sqrt(sum_sq_bf(x, dh) / (float)dh + eps));
    const int h = dh / 2;
    for (int i = 0; i < h; i += 16) {
        __m512 a = _mm512_mul_ps(ld_bf(x + i), r), b = _mm512_mul_ps(ld_bf(x + h + i), r);
        if (w) {
            a = _mm512_mul_ps(a, _mm512_loadu_ps(w + i));
            b = _mm512_mul_ps(b, _mm512_loadu_ps(w + h + i));
        }
        if (cs) {
            const __m512 c = _mm512_loadu_ps(cs + i), s = _mm512_loadu_ps(sn + i);
            _mm512_storeu_ps(y + i, _mm512_fnmadd_ps(b, s, _mm512_mul_ps(a, c)));
            _mm512_storeu_ps(y + h + i, _mm512_fmadd_ps(a, s, _mm512_mul_ps(b, c)));
        } else {
            _mm512_storeu_ps(y + i, a);
            _mm512_storeu_ps(y + h + i, b);
        }
    }
}

/// RoPE tables of one head size: cos / sin [pos][dh / 2] of pos x inv_freq, as torch computes them in fp32
struct rope_table {
    int dh = 0, len = 0;
    float theta = 0;
    std::vector<float> cs, sn;
    void ensure(int n) {
        if (n <= len) return;
        const int h = dh / 2;
        std::vector<float> inv(h);
        for (int i = 0; i < h; i++) inv[i] = 1.0f / std::pow(theta, (float)(2 * i) / (float)dh);
        cs.resize((size_t)n * h);
        sn.resize((size_t)n * h);
        for (int p = len; p < n; p++)
            for (int i = 0; i < h; i++) {
                const float a = (float)p * inv[i];
                cs[(size_t)p * h + i] = std::cos(a);
                sn[(size_t)p * h + i] = std::sin(a);
            }
        len = n;
    }
};

/// dst[c * dp + r] = cvt(src[r * sp + c]) for r < rows, c < cols, in 32 x 32 tiles
template <typename Dst, typename Src, typename F>
inline void transpose(Dst* dst, size_t dp, const Src* src, size_t sp, int rows, int cols, F cvt, int nt) {
    const int tr = (rows + 31) / 32, tc = (cols + 31) / 32;
    #pragma omp parallel for num_threads(nt) schedule(static)
    for (int t = 0; t < tr * tc; t++) {
        const int r0 = t / tc * 32, c0 = t % tc * 32, r1 = std::min(rows, r0 + 32), c1 = std::min(cols, c0 + 32);
        for (int c = c0; c < c1; c++)
            for (int r = r0; r < r1; r++) dst[(size_t)c * dp + r] = cvt(src[(size_t)r * sp + c]);
    }
}

/// p [len] bf16 = the softmax of s [lo, hi) (bf16, scale 1) at lo .., zero elsewhere (len % 16 == 0); f: fp32
/// scratch of len
inline void softmax_row(uint16_t* p, const uint16_t* s, int lo, int hi, int len, float* f) {
    auto ld = [&](int c, __mmask16& k) {
        k = hi - c >= 16 ? (__mmask16)0xFFFF : (__mmask16)((1u << (hi - c)) - 1);
        return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_maskz_loadu_epi16(k, s + c)), 16));
    };
    __mmask16 k;
    __m512 m = _mm512_set1_ps(-std::numeric_limits<float>::infinity());
    for (int c = lo; c < hi; c += 16) { const __m512 v = ld(c, k); m = _mm512_mask_max_ps(m, k, m, v); }
    const __m512 mx = _mm512_set1_ps(_mm512_reduce_max_ps(m));
    std::fill(f, f + len, 0.0f);
    __m512 sum = _mm512_setzero_ps();
    for (int c = lo; c < hi; c += 16) {
        const __m512 e = exp512(_mm512_sub_ps(ld(c, k), mx));
        _mm512_mask_storeu_ps(f + c, k, e);
        sum = _mm512_mask_add_ps(sum, k, sum, e);
    }
    const __m512 r = _mm512_set1_ps(1.0f / _mm512_reduce_add_ps(sum));
    for (int c = 0; c < len; c += 16) st_bf(p + c, _mm512_mul_ps(_mm512_loadu_ps(f + c), r));
}

/// bidirectional attention of one sequence, scale 1, fp32: q [T][NH][dh], k / v [T][NKV][dh] (query head h reads kv
/// head h / (NH / NKV)), keys j with |i - j| <= window (window < 0: every key); o bf16 [T][NH dh]
inline void attention(uint16_t* o, const float* q, const float* k, const float* v, int T, int NH, int NKV, int dh,
                      int window, int nt) {
    const int g = NH / NKV;
    #pragma omp parallel num_threads(nt)
    {
        std::vector<float> s((size_t)T);
        std::vector<float> acc((size_t)dh);
        #pragma omp for schedule(dynamic, 8)
        for (int t = 0; t < T * NH; t++) {
            const int i = t / NH, h = t % NH, kv = h / g;
            const int lo = window < 0 ? 0 : std::max(0, i - window), hi = window < 0 ? T : std::min(T, i + window + 1);
            const float* qi = q + ((size_t)i * NH + h) * dh;
            float m = -std::numeric_limits<float>::infinity();
            for (int j = lo; j < hi; j++) {
                const float d = dot_f32(qi, k + ((size_t)j * NKV + kv) * dh, dh);
                s[j - lo] = d;
                m = std::max(m, d);
            }
            float sum = 0;
            for (int j = lo; j < hi; j++) { s[j - lo] = std::exp(s[j - lo] - m); sum += s[j - lo]; }
            std::fill(acc.begin(), acc.end(), 0.0f);
            for (int j = lo; j < hi; j++) {
                const __m512 p = _mm512_set1_ps(s[j - lo]);
                const float* vj = v + ((size_t)j * NKV + kv) * dh;
                for (int d = 0; d < dh; d += 16)
                    _mm512_storeu_ps(&acc[d], _mm512_fmadd_ps(p, _mm512_loadu_ps(vj + d), _mm512_loadu_ps(&acc[d])));
            }
            const __m512 r = _mm512_set1_ps(1.0f / sum);
            uint16_t* oi = o + (size_t)i * NH * dh + (size_t)h * dh;
            for (int d = 0; d < dh; d += 16) st_bf(oi + d, _mm512_mul_ps(_mm512_loadu_ps(&acc[d]), r));
        }
    }
}

struct stage_timer {
    bool on = std::getenv("EMBEDDING_GEMMA2_PROFILE") != nullptr;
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
        std::fprintf(stderr, "embedding_gemma2 profile (%d tokens, %d rows, %.1f ms):", tokens, rows, tot);
        for (auto& a : acc) std::fprintf(stderr, "  %s %.2f", a.first.c_str(), a.second);
        std::fprintf(stderr, "\n");
    }
};

inline void check_tensor(SafeTensors& st, const std::string& name, const char* dtype, size_t byte_size) {
    if (!st.has_tensor(name)) throw std::runtime_error("embedding_gemma2: missing tensor " + name);
    const tensor_metadata m = st.get_tensor_metadata(name);
    if (m.dtype != dtype || m.byte_size != byte_size)
        throw std::runtime_error("embedding_gemma2: tensor " + name + " is " + m.dtype + " of " + std::to_string(m.byte_size) +
                                 " bytes, expected " + dtype + " of " + std::to_string(byte_size));
}

/// a BF16 vector of n as fp32
inline std::vector<float> load_f32(SafeTensors& st, const std::string& name, size_t n) {
    check_tensor(st, name, "BF16", n * 2);
    buffer<bf16> b;
    st.load_weights(b, name);
    std::vector<float> v(n);
    for (size_t i = 0; i < n; i++) v[i] = bf2f(u16p(b.data())[i]);
    return v;
}

/// a bfp16 matrix [N, K / 8, 9] of the package (the converter's bfp16_pack)
inline void load_bfp16(SafeTensors& st, buffer<uint8_t>& b, const std::string& name, size_t N, size_t K) {
    check_tensor(st, name, "U8", N * K / 8 * 9);
    b.release();   // load_weights sizes an empty buffer to the tensor
    st.load_weights(b, name);
}

}  // namespace eg2_host
