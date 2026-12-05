// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file qwen4_moe_speculate.cpp
/// \brief Level-2 MTP Speculative Decoding for Qwen4-35B-A3B:
///        - MTP Draft Head (blk.40 loaded from sibling `mtp.q4nx`, executed on stateless `q4k_mm8.xclbin` + VNNI MoE)
///        - Hybrid Batch-K Verify (`q4k_mm8.xclbin` for dense projections, shared experts & lm_head8 +
///          AVX512-VNNI grouped MoE + AVX512 HC/PLE/DeltaNet/Attention with exact prefix rollback)

#include "qwen4_moe_npu_detail.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <numeric>
#include <sstream>
#include <stdexcept>
#ifdef __linux__
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif
#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

bool spec_env_enabled(const char* name) {
    const char* v = std::getenv(name);
    if (!v || v[0] == '\0') return false;
    return std::string(v) != "0" && std::string(v) != "false" && std::string(v) != "FALSE";
}

int spec_env_int(const char* name, int fallback) {
    const char* v = std::getenv(name);
    if (!v || v[0] == '\0') return fallback;
    try {
        return std::stoi(v);
    } catch (...) {
        return fallback;
    }
}

void spec_drop_cache(const std::string& path) {
#ifdef __linux__
    if (path.empty()) return;
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd >= 0) {
        (void)::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
        ::close(fd);
    }
#else
    (void)path;
#endif
}

void spec_pin_buf(const void* ptr, size_t bytes, bool allow_mlock) {
#ifdef __linux__
    if (!ptr || bytes == 0) return;
    static const size_t page_sz = static_cast<size_t>(::sysconf(_SC_PAGESIZE));
    const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
    const uintptr_t aligned = addr & ~(static_cast<uintptr_t>(page_sz) - 1u);
    const size_t len = bytes + static_cast<size_t>(addr - aligned);
    (void)::madvise(reinterpret_cast<void*>(aligned), len, MADV_WILLNEED);
    if (allow_mlock) {
        (void)::mlock(reinterpret_cast<const void*>(aligned), len);
    }
#else
    (void)ptr; (void)bytes; (void)allow_mlock;
#endif
}

std::vector<float> st_load_f32_vec(SafeTensors& st, const std::string& name, size_t expected, bool sub_one) {
    tensor_metadata meta = st.get_tensor_metadata(name);
    buffer<u8> raw;
    st.load_weights(raw, name);
    std::vector<float> out(expected, 0.0f);
    if (meta.dtype == "F32") {
        const size_t n = std::min(expected, raw.size() / sizeof(float));
        std::memcpy(out.data(), raw.data(), n * sizeof(float));
    } else if (meta.dtype == "BF16") {
        const size_t n = std::min(expected, raw.size() / sizeof(uint16_t));
        const uint16_t* src = reinterpret_cast<const uint16_t*>(raw.data());
        for (size_t i = 0; i < n; ++i) out[i] = qwen4_cpu::bf16_bits_to_f32(src[i]);
    } else {
        throw std::runtime_error("qwen4_mtp: unexpected dtype '" + meta.dtype + "' for " + name);
    }
    if (sub_one) {
        for (float& v : out) v -= 1.0f;
    }
    return out;
}

std::vector<uint16_t> st_load_bf16_mat(SafeTensors& st, const std::string& name, int rows, int cols) {
    tensor_metadata meta = st.get_tensor_metadata(name);
    const size_t expected = static_cast<size_t>(rows) * static_cast<size_t>(cols);
    if (meta.dtype == "BF16") {
        buffer<u8> raw;
        st.load_weights(raw, name);
        std::vector<uint16_t> out(expected, 0);
        const size_t n = std::min(expected, raw.size() / sizeof(uint16_t));
        std::memcpy(out.data(), raw.data(), n * sizeof(uint16_t));
        return out;
    }
    std::vector<float> tmp = st_load_f32_vec(st, name, expected, false);
    std::vector<uint16_t> out(expected, 0);
    qwen4_avx512::convert_f32_to_bf16(out.data(), tmp.data(), expected);
    return out;
}

/// Vectorized AVX-512 single-step DeltaNet recurrence for one head (S is [d_k, d_v] = [128, 128] float).
inline void deltanet_step_head_avx512(
    float* S_hv,          // [d_k, d_v] updated in-place
    float* oh,            // [d_v] output (may be nullptr during replay!)
    const float* qh,      // [d_k] (may be nullptr during replay!)
    const float* kh,      // [d_k]
    const float* vh,      // [d_v]
    float decay_hv,
    float beta_hv,
    int d_k,
    int d_v
) {
#if defined(__AVX512F__)
    alignas(64) float kv_mem[128];
    const __m512 v_decay = _mm512_set1_ps(decay_hv);
    const __m512 v_beta = _mm512_set1_ps(beta_hv);
    for (int dv = 0; dv < d_v; dv += 16) {
        _mm512_store_ps(kv_mem + dv, _mm512_setzero_ps());
    }
    for (int dk = 0; dk < d_k; ++dk) {
        float* S_row = S_hv + static_cast<size_t>(dk) * d_v;
        const __m512 vk = _mm512_set1_ps(kh[dk]);
        for (int dv = 0; dv < d_v; dv += 16) {
            __m512 sd = _mm512_mul_ps(_mm512_loadu_ps(S_row + dv), v_decay);
            _mm512_storeu_ps(S_row + dv, sd);
            __m512 km = _mm512_load_ps(kv_mem + dv);
            _mm512_store_ps(kv_mem + dv, _mm512_fmadd_ps(sd, vk, km));
        }
    }
    alignas(64) float delta[128];
    for (int dv = 0; dv < d_v; dv += 16) {
        __m512 d = _mm512_mul_ps(_mm512_sub_ps(_mm512_loadu_ps(vh + dv), _mm512_load_ps(kv_mem + dv)), v_beta);
        _mm512_store_ps(delta + dv, d);
        if (oh) _mm512_storeu_ps(oh + dv, _mm512_setzero_ps());
    }
    if (oh && qh) {
        for (int dk = 0; dk < d_k; ++dk) {
            float* S_row = S_hv + static_cast<size_t>(dk) * d_v;
            const __m512 vk = _mm512_set1_ps(kh[dk]);
            const __m512 vq = _mm512_set1_ps(qh[dk]);
            for (int dv = 0; dv < d_v; dv += 16) {
                __m512 sn = _mm512_fmadd_ps(vk, _mm512_load_ps(delta + dv), _mm512_loadu_ps(S_row + dv));
                _mm512_storeu_ps(S_row + dv, sn);
                __m512 o = _mm512_loadu_ps(oh + dv);
                _mm512_storeu_ps(oh + dv, _mm512_fmadd_ps(sn, vq, o));
            }
        }
    } else {
        for (int dk = 0; dk < d_k; ++dk) {
            float* S_row = S_hv + static_cast<size_t>(dk) * d_v;
            const __m512 vk = _mm512_set1_ps(kh[dk]);
            for (int dv = 0; dv < d_v; dv += 16) {
                __m512 sn = _mm512_fmadd_ps(vk, _mm512_load_ps(delta + dv), _mm512_loadu_ps(S_row + dv));
                _mm512_storeu_ps(S_row + dv, sn);
            }
        }
    }
#else
    std::vector<float> kv_mem(d_v, 0.0f);
    for (int dk = 0; dk < d_k; ++dk) {
        float* S_row = S_hv + static_cast<size_t>(dk) * d_v;
        const float kval = kh[dk];
        for (int dv = 0; dv < d_v; ++dv) {
            const float sd = S_row[dv] * decay_hv;
            S_row[dv] = sd;
            kv_mem[dv] += sd * kval;
        }
    }
    std::vector<float> delta(d_v);
    for (int dv = 0; dv < d_v; ++dv) {
        delta[dv] = (vh[dv] - kv_mem[dv]) * beta_hv;
        if (oh) oh[dv] = 0.0f;
    }
    for (int dk = 0; dk < d_k; ++dk) {
        float* S_row = S_hv + static_cast<size_t>(dk) * d_v;
        const float kval = kh[dk];
        const float qval = qh ? qh[dk] : 0.0f;
        for (int dv = 0; dv < d_v; ++dv) {
            const float sn = S_row[dv] + kval * delta[dv];
            S_row[dv] = sn;
            if (oh) oh[dv] += sn * qval;
        }
    }
#endif
}

/// Vectorized AVX-512 causal GQA attention + sigmoid output gate over BF16 K/V caches [0..kv_len-1].
inline void causal_gqa_bf16_avx512(
    float* out_t,
    const float* q_normed,
    const float* g_raw,
    const bf16* kc_base,
    const bf16* vc_base,
    int kv_len,
    int H,
    int KVH,
    int DH,
    int DK,
    int DV,
    float inv_sqrt_dh
) {
    const int group_sz = H / KVH;
    const uint16_t* kc_u16 = reinterpret_cast<const uint16_t*>(kc_base);
    const uint16_t* vc_u16 = reinterpret_cast<const uint16_t*>(vc_base);

    #pragma omp parallel for schedule(static) num_threads(qwen4_avx512::hc_decode_threads())
    for (int h = 0; h < H; ++h) {
        const int kvh = h / group_sz;
        const float* qh = q_normed + h * DH;
        const float* gh = g_raw + h * DH;
        float* oh = out_t + h * DH;
        std::vector<float> scores(kv_len);
        float max_s = -1e30f;

        for (int s = 0; s < kv_len; ++s) {
            const uint16_t* ks = kc_u16 + static_cast<size_t>(s) * DK + kvh * DH;
            float dot = 0.0f;
#if defined(__AVX512F__)
            __m512 acc0 = _mm512_setzero_ps();
            __m512 acc1 = _mm512_setzero_ps();
            int d = 0;
            for (; d + 32 <= DH; d += 32) {
                acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(qh + d), qwen4_avx512::detail::load_bf16x16_to_f32(ks + d), acc0);
                acc1 = _mm512_fmadd_ps(_mm512_loadu_ps(qh + d + 16), qwen4_avx512::detail::load_bf16x16_to_f32(ks + d + 16), acc1);
            }
            acc0 = _mm512_add_ps(acc0, acc1);
            for (; d + 16 <= DH; d += 16) {
                acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(qh + d), qwen4_avx512::detail::load_bf16x16_to_f32(ks + d), acc0);
            }
            dot = _mm512_reduce_add_ps(acc0);
            for (; d < DH; ++d) dot += qh[d] * qwen4_avx512::bf16_to_f32(ks[d]);
#else
            for (int d = 0; d < DH; ++d) dot += qh[d] * qwen4_avx512::bf16_to_f32(ks[d]);
#endif
            dot *= inv_sqrt_dh;
            scores[s] = dot;
            if (dot > max_s) max_s = dot;
        }

        float denom = 0.0f;
        for (int s = 0; s < kv_len; ++s) {
            scores[s] = std::exp(scores[s] - max_s);
            denom += scores[s];
        }
        const float inv_denom = 1.0f / std::max(denom, 1e-12f);
        std::memset(oh, 0, static_cast<size_t>(DH) * sizeof(float));

        for (int s = 0; s < kv_len; ++s) {
            const float p = scores[s] * inv_denom;
            const uint16_t* vs = vc_u16 + static_cast<size_t>(s) * DV + kvh * DH;
#if defined(__AVX512F__)
            const __m512 vp = _mm512_set1_ps(p);
            int d = 0;
            for (; d + 16 <= DH; d += 16) {
                __m512 ov = _mm512_loadu_ps(oh + d);
                ov = _mm512_fmadd_ps(vp, qwen4_avx512::detail::load_bf16x16_to_f32(vs + d), ov);
                _mm512_storeu_ps(oh + d, ov);
            }
            for (; d < DH; ++d) oh[d] += p * qwen4_avx512::bf16_to_f32(vs[d]);
#else
            for (int d = 0; d < DH; ++d) oh[d] += p * qwen4_avx512::bf16_to_f32(vs[d]);
#endif
        }
        for (int d = 0; d < DH; ++d) {
            oh[d] *= qwen4_cpu::sigmoid_f32(gh[d]);
        }
    }
}

/// Fast AVX-512 F32 GEMM `Y[T, N] = X[T, K] @ W[N, K]^T` reading each weight row ONCE for all T<=8 tokens.
inline void linear_f32_batch_avx512(
    float* Y,
    const float* X,
    const float* W,
    int T,
    int K,
    int N
) {
    if (T < 1 || T > 8) {
        qwen4_cpu::linear_f32(Y, X, W, T, K, N);
        return;
    }
    #pragma omp parallel for schedule(static) num_threads(qwen4_avx512::hc_decode_threads()) if (N >= 128)
    for (int n = 0; n < N; ++n) {
        const float* wn = W + static_cast<size_t>(n) * K;
#if defined(__AVX512F__)
        __m512 acc[8];
        for (int t = 0; t < T; ++t) acc[t] = _mm512_setzero_ps();
        int k = 0;
        for (; k + 16 <= K; k += 16) {
            const __m512 wv = _mm512_loadu_ps(wn + k);
            for (int t = 0; t < T; ++t) {
                acc[t] = _mm512_fmadd_ps(_mm512_loadu_ps(X + static_cast<size_t>(t) * K + k), wv, acc[t]);
            }
        }
        for (int t = 0; t < T; ++t) {
            float s = _mm512_reduce_add_ps(acc[t]);
            for (int kk = k; kk < K; ++kk) s += X[static_cast<size_t>(t) * K + kk] * wn[kk];
            Y[static_cast<size_t>(t) * N + n] = s;
        }
#else
        for (int t = 0; t < T; ++t) {
            float s = 0.0f;
            const float* xt = X + static_cast<size_t>(t) * K;
            for (int k = 0; k < K; ++k) s += xt[k] * wn[k];
            Y[static_cast<size_t>(t) * N + n] = s;
        }
#endif
    }
}

/// Fast deterministic xorshift64* -> Uniform float in [0, 1).
inline float spec_rand_f32(uint64_t& state) {
    if (state == 0) state = 0x9e3779b97f4a7c15ULL;
    uint64_t x = state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    state = x;
    return static_cast<float>((x * 0x2545F4914F6CDD1DULL) >> 40) * (1.0f / 16777216.0f);
}

using SparseDist = std::vector<std::pair<int, float>>;

/// Build sparse top-K + nucleus top-P softmax distribution from BF16 logits (O(V) single-pass top-K heap!).
/// If `vocab_map != nullptr`, maps compact index `i` -> real token ID `vocab_map[i]`.
inline void build_sparse_dist_bf16(
    SparseDist& out,
    const bf16* logits,
    int n_logits,
    const int* vocab_map,
    float temperature,
    int top_k,
    float top_p
) {
    out.clear();
    if (n_logits <= 0) return;
    const int K_eff = (top_k > 0 && top_k < n_logits) ? std::min(top_k, 128) : 64;
    const float inv_t = 1.0f / std::max(temperature, 1e-5f);

    // Maintain min-heap of top K_eff (logit, index) pairs in O(n_logits) without sorting all 248K entries!
    std::vector<std::pair<float, int>> heap;
    heap.reserve(K_eff + 1);
    auto cmp_min = [](const std::pair<float, int>& a, const std::pair<float, int>& b) {
        return a.first > b.first;
    };
    float min_in_heap = -1e30f;
    for (int i = 0; i < n_logits; ++i) {
        const float lv = static_cast<float>(logits[i]);
        if (static_cast<int>(heap.size()) < K_eff) {
            heap.emplace_back(lv, i);
            if (static_cast<int>(heap.size()) == K_eff) {
                std::make_heap(heap.begin(), heap.end(), cmp_min);
                min_in_heap = heap.front().first;
            }
        } else if (lv > min_in_heap) {
            std::pop_heap(heap.begin(), heap.end(), cmp_min);
            heap.back() = {lv, i};
            std::push_heap(heap.begin(), heap.end(), cmp_min);
            min_in_heap = heap.front().first;
        }
    }
    std::sort(heap.begin(), heap.end(), [](const auto& a, const auto& b) { return a.first > b.first; });

    const float max_l = heap[0].first;
    std::vector<float> probs(heap.size());
    float sum_p = 0.0f;
    for (size_t i = 0; i < heap.size(); ++i) {
        probs[i] = std::exp((heap[i].first - max_l) * inv_t);
        sum_p += probs[i];
    }
    const float inv_sum = 1.0f / std::max(sum_p, 1e-12f);
    float cum = 0.0f;
    float kept_sum = 0.0f;
    for (size_t i = 0; i < heap.size(); ++i) {
        const float p = probs[i] * inv_sum;
        const int real_id = vocab_map ? vocab_map[heap[i].second] : heap[i].second;
        out.emplace_back(real_id, p);
        cum += p;
        kept_sum += p;
        if (top_p > 0.0f && top_p < 1.0f && cum >= top_p && i >= 0) break;
    }
    const float renorm = 1.0f / std::max(kept_sum, 1e-12f);
    for (auto& kv : out) kv.second *= renorm;
}

inline int sample_sparse_dist(const SparseDist& dist, uint64_t& rng, float* out_prob = nullptr) {
    if (dist.empty()) {
        if (out_prob) *out_prob = 1.0f;
        return 0;
    }
    const float u = spec_rand_f32(rng);
    float acc = 0.0f;
    for (const auto& kv : dist) {
        acc += kv.second;
        if (u <= acc) {
            if (out_prob) *out_prob = kv.second;
            return kv.first;
        }
    }
    if (out_prob) *out_prob = dist.back().second;
    return dist.back().first;
}

inline float lookup_sparse_prob(const SparseDist& dist, int tok_id) {
    for (const auto& kv : dist) {
        if (kv.first == tok_id) return kv.second;
    }
    return 0.0f;
}

/// Sample from normalized residual distribution max(0, p - q) (Leviathan et al. 2023).
inline int sample_residual_dist(const SparseDist& p, const SparseDist& q, uint64_t& rng) {
    SparseDist res;
    res.reserve(p.size());
    float sum = 0.0f;
    for (const auto& kv : p) {
        const float diff = kv.second - lookup_sparse_prob(q, kv.first);
        if (diff > 0.0f) {
            res.emplace_back(kv.first, diff);
            sum += diff;
        }
    }
    if (sum <= 1e-12f || res.empty()) {
        return sample_sparse_dist(p, rng);
    }
    const float inv_s = 1.0f / sum;
    for (auto& kv : res) kv.second *= inv_s;
    return sample_sparse_dist(res, rng);
}

}  // namespace

// ============================================================================
// MTP Initialization & Weight Loading
// ============================================================================

void qwen4_moe_npu::Impl::init_mtp_xclbin() {
    has_npu_mm8 = false;
    mm8_app_manager = nullptr;
    if (use_cpu_ref || npu == nullptr || !desc.npu_layout_ready || spec_env_enabled("FLM_DISABLE_SPECULATION")) {
        return;
    }
    const std::string mm8_path = qwen4_prefill_cpu::resolve_xclbin_path(config, "q4k_mm8.xclbin", false);
    if (mm8_path.empty()) {
        return;
    }
    try {
        mm8_app_manager = npu->register_xclbin(mm8_path);
        if (mm8_app_manager != nullptr) {
            const int max_rounds = static_cast<int>((desc.vocab_size_padded + 1023u) / 1024u);
            mm8_runner.init(mm8_app_manager, max_rounds);
            has_npu_mm8 = mm8_runner.ready();
        }
    } catch (const std::exception& e) {
        header_print("warning", std::string("qwen4_moe_npu: q4k_mm8.xclbin unavailable, MTP speculation disabled: ") + e.what());
        mm8_app_manager = nullptr;
        has_npu_mm8 = false;
    }
}

void qwen4_moe_npu::Impl::load_mtp_weights(int hc_mode_int) {
    mtp.loaded = false;
    if (spec_env_enabled("FLM_DISABLE_SPECULATION")) return;
    if (!has_npu_mm8 || !has_npu_decode_layer || !npu_layer_bos_ready || !use_npu_lm_head_q4k || config.model_path.empty()) {
        return;
    }

    const std::string mtp_path = config.model_path + "/mtp.q4nx";
    if (!std::filesystem::exists(mtp_path)) {
        return;
    }

    try {
        SafeTensors st(mtp_path);
        const nlohmann::json meta = st.get_metadata();
        bool norm_plus1 = true;
        if (meta.is_object() && meta.contains("rms_norm_already_plus_one")) {
            if (meta["rms_norm_already_plus_one"].is_boolean()) {
                norm_plus1 = meta["rms_norm_already_plus_one"].get<bool>();
            } else if (meta["rms_norm_already_plus_one"].is_string()) {
                const std::string s = meta["rms_norm_already_plus_one"].get<std::string>();
                norm_plus1 = (s == "true" || s == "1" || s == "TRUE");
            }
        }

        // 1. MTP fusion & head tensors
        mtp.enorm = st_load_f32_vec(st, "model.mtp.enorm.weight", desc.D, norm_plus1);
        mtp.hnorm = st_load_f32_vec(st, "model.mtp.hnorm.weight", desc.hc_hidden_size, norm_plus1);
        mtp.eh_proj_bf16 = st_load_bf16_mat(st, "model.mtp.eh_proj.weight", static_cast<int>(desc.D), static_cast<int>(2 * desc.D));

        auto load_mtp_hc = [&](Qwen4HCWeights& dst, const std::string& base, bool has_inject) {
            dst.hc_norm = st_load_f32_vec(st, base + ".hc_norm.weight", desc.hc_hidden_size, norm_plus1);
            auto down_b = st_load_bf16_mat(st, base + ".input_mix_weight_down.weight", static_cast<int>(desc.hc_lowrank), static_cast<int>(desc.hc_hidden_size));
            auto up_b = st_load_bf16_mat(st, base + ".input_mix_weight_up.weight", static_cast<int>(desc.hc_hidden_size), static_cast<int>(desc.hc_lowrank));
            if (hc_mode_int == 2) {  // Q4
                dst.down_q4 = qwen4_avx512::Q4Block32Matrix::from_bf16(down_b.data(), static_cast<int>(desc.hc_lowrank), static_cast<int>(desc.hc_hidden_size));
                dst.up_q4 = qwen4_avx512::Q4Block32Matrix::from_bf16(up_b.data(), static_cast<int>(desc.hc_hidden_size), static_cast<int>(desc.hc_lowrank));
                dst.down_i8 = {}; dst.up_i8 = {}; dst.input_mix_down.clear(); dst.input_mix_up.clear();
            } else if (hc_mode_int == 1) {  // I8
                dst.down_i8 = qwen4_avx512::I8Block256Matrix::from_bf16(down_b.data(), static_cast<int>(desc.hc_lowrank), static_cast<int>(desc.hc_hidden_size));
                dst.up_i8 = qwen4_avx512::I8Block256Matrix::from_bf16(up_b.data(), static_cast<int>(desc.hc_hidden_size), static_cast<int>(desc.hc_lowrank));
                dst.down_q4 = {}; dst.up_q4 = {}; dst.input_mix_down.clear(); dst.input_mix_up.clear();
            } else {
                dst.input_mix_down = std::move(down_b);
                dst.input_mix_up = std::move(up_b);
                dst.down_i8 = {}; dst.up_i8 = {}; dst.down_q4 = {}; dst.up_q4 = {};
            }
            if (has_inject) {
                dst.block_inject = st_load_bf16_mat(st, base + ".block_inject_weight.weight", static_cast<int>(desc.hc_count), static_cast<int>(desc.hc_hidden_size));
            } else {
                dst.block_inject.clear();
            }
        };

        load_mtp_hc(mtp.hc_head, "model.mtp.hc_head", false);
        mtp.layer.is_attn = true;
        load_mtp_hc(mtp.layer.attn_hc, "model.mtp.layer.attn_hyper_connection", true);
        load_mtp_hc(mtp.layer.mlp_hc, "model.mtp.layer.mlp_hyper_connection", true);
        mtp.layer.attn_q_norm = st_load_f32_vec(st, "model.mtp.layer.self_attn.q_norm.weight", desc.DH, norm_plus1);
        mtp.layer.attn_k_norm = st_load_f32_vec(st, "model.mtp.layer.self_attn.k_norm.weight", desc.DH, norm_plus1);
        mtp.layer.moe_shared_gate_inp = st_load_f32_vec(st, "model.mtp.layer.shared_expert_gate.weight", desc.D, false);
        {
            // Stored transposed [D, num_experts] in mtp.q4nx, transpose to [num_experts, D]
            std::vector<float> r_t = st_load_f32_vec(st, "model.mtp.layer.moe_router.weight", static_cast<size_t>(desc.D) * desc.num_experts, false);
            mtp.layer.moe_router.resize(r_t.size());
            for (uint32_t d = 0; d < desc.D; ++d) {
                for (int e = 0; e < desc.num_experts; ++e) {
                    mtp.layer.moe_router[static_cast<size_t>(e) * desc.D + d] = r_t[static_cast<size_t>(d) * desc.num_experts + e];
                }
            }
        }

        // 2. Allocate compact ~18 MB NPU BO for blk.40 dense+shared projections + host buffer for 256 routed experts
        //    (keeps ~465 MB of cold routed experts out of unswappable pinned kernel BO memory!)
        auto& awd = static_cast<qwen4_moe_attn_layer&>(*desc.weight_desc[desc.attn_idx]);
        const size_t q_sz = awd.attn_q.get_size();
        const size_t k_sz = awd.attn_k.get_size();
        const size_t v_sz = awd.attn_v.get_size();
        const size_t g_sz = awd.attn_gate.get_size();
        const size_t o_sz = awd.attn_output.get_size();
        const size_t sh_ug_sz = awd.ffn_up_shexp.get_size() + awd.ffn_gate_shexp.get_size();
        const size_t sh_dn_sz = awd.ffn_down_shexp.get_size();

        mtp.bo_attn_q_off = 0;
        const size_t bo_attn_k_off = mtp.bo_attn_q_off + q_sz;
        const size_t bo_attn_v_off = bo_attn_k_off + k_sz;
        const size_t bo_attn_g_off = bo_attn_v_off + v_sz;
        mtp.bo_attn_o_off = bo_attn_g_off + g_sz;
        mtp.bo_sh_ug_off = mtp.bo_attn_o_off + o_sz;
        mtp.bo_sh_dn_off = mtp.bo_sh_ug_off + sh_ug_sz;
        const size_t dense_bytes = ((mtp.bo_sh_dn_off + sh_dn_sz + 4095ull) / 4096ull) * 4096ull;

        mtp.dense_bo = mm8_app_manager->create_bo_buffer<u8>(dense_bytes);
        mtp.k_cache.assign(static_cast<size_t>(MAX_L) * desc.DK, static_cast<bf16>(0.0f));
        mtp.v_cache.assign(static_cast<size_t>(MAX_L) * desc.DV, static_cast<bf16>(0.0f));

        u8* dense_base = mtp.dense_bo.data();
        {
            buffer<u8> w_q, w_k, w_v, w_o;
            st.load_weights(w_q, "model.mtp.layer.self_attn.q_proj.weight");
            st.load_weights(w_k, "model.mtp.layer.self_attn.k_proj.weight");
            st.load_weights(w_v, "model.mtp.layer.self_attn.v_proj.weight");
            st.load_weights(w_o, "model.mtp.layer.self_attn.o_proj.weight");
            const size_t half_q = w_q.size() / 2;
            qwen4_moe_desc::reorder_cpy(dense_base + mtp.bo_attn_q_off, w_q.data(), half_q, static_cast<int>(desc.D), flm_q4k, 2);
            qwen4_moe_desc::reorder_cpy(dense_base + bo_attn_k_off, w_k, static_cast<int>(desc.D), flm_q4k, 2);
            qwen4_moe_desc::reorder_cpy(dense_base + bo_attn_v_off, w_v, static_cast<int>(desc.D), flm_q4k, 2);
            qwen4_moe_desc::reorder_cpy(dense_base + bo_attn_g_off, w_q.data() + half_q, half_q, static_cast<int>(desc.D), flm_q4k, 2);
            qwen4_moe_desc::reorder_cpy(dense_base + mtp.bo_attn_o_off, w_o, static_cast<int>(desc.DQ), flm_q4k, 2);
        }
        {
            buffer<u8> w_up_sh, w_gate_sh, w_down_sh;
            st.load_weights(w_up_sh, "model.mtp.layer.mlp.share_up_exps_proj.weight");
            st.load_weights(w_gate_sh, "model.mtp.layer.mlp.share_gate_exps_proj.weight");
            st.load_weights(w_down_sh, "model.mtp.layer.mlp.share_down_exps_proj.weight");
            const int slices = static_cast<int>(desc.shared_intermediate_size) / 512;
            const size_t slice_size = w_up_sh.size() / static_cast<size_t>(slices);
            u8* dst_sh = dense_base + mtp.bo_sh_ug_off;
            for (int s = 0; s < slices; ++s) {
                qwen4_moe_desc::reorder_cpy(dst_sh, w_up_sh.data() + s * slice_size, slice_size, static_cast<int>(desc.D), flm_q4k, 2);
                dst_sh += slice_size;
                qwen4_moe_desc::reorder_cpy(dst_sh, w_gate_sh.data() + s * slice_size, slice_size, static_cast<int>(desc.D), flm_q4k, 2);
                dst_sh += slice_size;
            }
            qwen4_moe_desc::reorder_cpy(dense_base + mtp.bo_sh_dn_off, w_down_sh, static_cast<int>(desc.shared_intermediate_size), flm_q4k, 2);
        }
        mtp.dense_bo.sync_to_device();

        // Pack 256 routed experts into normal swappable host vector (CPU AVX512-VNNI only).
        // Supports pre-quantized `.q3_a64` tensors in mtp.q4nx OR on-the-fly Q3_A64 under 16GB `q2*` profiles!
        mtp.routed_exps.clear();
        mtp.routed_q3 = qwen4_vnni::LayerQ3A64Experts{};
        const bool mtp_has_preq_q3 = st.has_tensor("model.mtp.layer.mlp.up_exps_proj.q3_a64") &&
                                     st.has_tensor("model.mtp.layer.mlp.gate_exps_proj.q3_a64") &&
                                     st.has_tensor("model.mtp.layer.mlp.down_exps_proj.q3_a64");
        if (mtp_has_preq_q3 || is_q2_mode()) {
            const int inter_int = static_cast<int>(desc.intermediate_size);
            const int D_int = static_cast<int>(desc.D);
            mtp.routed_q3.up_stride_per_exp = static_cast<size_t>(inter_int) * static_cast<size_t>(D_int / 64);
            mtp.routed_q3.dn_stride_per_exp = static_cast<size_t>(D_int) * static_cast<size_t>(inter_int / 64);
            mtp.routed_q3.up.resize(static_cast<size_t>(desc.num_experts) * mtp.routed_q3.up_stride_per_exp);
            mtp.routed_q3.gate.resize(static_cast<size_t>(desc.num_experts) * mtp.routed_q3.up_stride_per_exp);
            mtp.routed_q3.down.resize(static_cast<size_t>(desc.num_experts) * mtp.routed_q3.dn_stride_per_exp);
            if (mtp_has_preq_q3) {
                buffer<u8> raw_u, raw_g, raw_d;
                st.load_weights(raw_u, "model.mtp.layer.mlp.up_exps_proj.q3_a64");
                st.load_weights(raw_g, "model.mtp.layer.mlp.gate_exps_proj.q3_a64");
                st.load_weights(raw_d, "model.mtp.layer.mlp.down_exps_proj.q3_a64");
                std::memcpy(mtp.routed_q3.up.data(), raw_u.data(), std::min(raw_u.size(), mtp.routed_q3.up.size() * sizeof(qwen4_vnni::Q3A64Group)));
                std::memcpy(mtp.routed_q3.gate.data(), raw_g.data(), std::min(raw_g.size(), mtp.routed_q3.gate.size() * sizeof(qwen4_vnni::Q3A64Group)));
                std::memcpy(mtp.routed_q3.down.data(), raw_d.data(), std::min(raw_d.size(), mtp.routed_q3.down.size() * sizeof(qwen4_vnni::Q3A64Group)));
            } else {
                {
                    buffer<u8> w_up_exps, w_gate_exps;
                    st.load_weights(w_up_exps, "model.mtp.layer.mlp.up_exps_proj.weight");
                    st.load_weights(w_gate_exps, "model.mtp.layer.mlp.gate_exps_proj.weight");
                    const size_t sz_per_exp = w_up_exps.size() / static_cast<size_t>(desc.num_experts);
                    #pragma omp parallel for schedule(static) num_threads(qwen4_avx512::hc_decode_threads())
                    for (int e = 0; e < desc.num_experts; ++e) {
                        qwen4_vnni::convert_flm_q4k_to_q3_a64(
                            mtp.routed_q3.up.data() + static_cast<size_t>(e) * mtp.routed_q3.up_stride_per_exp,
                            w_up_exps.data() + static_cast<size_t>(e) * sz_per_exp,
                            inter_int, D_int
                        );
                        qwen4_vnni::convert_flm_q4k_to_q3_a64(
                            mtp.routed_q3.gate.data() + static_cast<size_t>(e) * mtp.routed_q3.up_stride_per_exp,
                            w_gate_exps.data() + static_cast<size_t>(e) * sz_per_exp,
                            inter_int, D_int
                        );
                    }
                }
                {
                    buffer<u8> w_down_exps;
                    st.load_weights(w_down_exps, "model.mtp.layer.mlp.down_exps_proj.weight");
                    const size_t sz_per_exp = w_down_exps.size() / static_cast<size_t>(desc.num_experts);
                    #pragma omp parallel for schedule(static) num_threads(qwen4_avx512::hc_decode_threads())
                    for (int e = 0; e < desc.num_experts; ++e) {
                        qwen4_vnni::convert_flm_q4k_to_q3_a64(
                            mtp.routed_q3.down.data() + static_cast<size_t>(e) * mtp.routed_q3.dn_stride_per_exp,
                            w_down_exps.data() + static_cast<size_t>(e) * sz_per_exp,
                            D_int, inter_int
                        );
                    }
                }
            }
        } else {
            mtp.routed_down_off = static_cast<size_t>(desc.num_experts) * 2u * desc.size_per_expert;
            const size_t routed_total = mtp.routed_down_off + static_cast<size_t>(desc.num_experts) * desc.size_per_expert;
            mtp.routed_exps.resize(routed_total);
            {
                buffer<u8> w_up_exps, w_gate_exps;
                st.load_weights(w_up_exps, "model.mtp.layer.mlp.up_exps_proj.weight");
                st.load_weights(w_gate_exps, "model.mtp.layer.mlp.gate_exps_proj.weight");
                const size_t sz_per_exp = w_up_exps.size() / static_cast<size_t>(desc.num_experts);
                const int slices = static_cast<int>(desc.intermediate_size) / 128;
                const size_t slice_size = sz_per_exp / static_cast<size_t>(slices);
                u8* dst_ug = mtp.routed_exps.data();
                for (int e = 0; e < desc.num_experts; ++e) {
                    const u8* eu = w_up_exps.data() + static_cast<size_t>(e) * sz_per_exp;
                    const u8* eg = w_gate_exps.data() + static_cast<size_t>(e) * sz_per_exp;
                    for (int s = 0; s < slices; ++s) {
                        qwen4_moe_desc::reorder_cpy(dst_ug, eu + s * slice_size, slice_size, static_cast<int>(desc.D), flm_q4k, 4);
                        dst_ug += slice_size;
                        qwen4_moe_desc::reorder_cpy(dst_ug, eg + s * slice_size, slice_size, static_cast<int>(desc.D), flm_q4k, 4);
                        dst_ug += slice_size;
                    }
                }
            }
            {
                buffer<u8> w_down_exps;
                st.load_weights(w_down_exps, "model.mtp.layer.mlp.down_exps_proj.weight");
                const size_t sz_per_exp = w_down_exps.size() / static_cast<size_t>(desc.num_experts);
                u8* dst_dn = mtp.routed_exps.data() + mtp.routed_down_off;
                for (int e = 0; e < desc.num_experts; ++e) {
                    qwen4_moe_desc::reorder_cpy(
                        dst_dn + static_cast<size_t>(e) * sz_per_exp,
                        w_down_exps.data() + static_cast<size_t>(e) * sz_per_exp,
                        sz_per_exp, static_cast<int>(desc.intermediate_size), flm_q4k, 4
                    );
                }
            }
        }

        // 3. Optional multilingual top-64K draft LM head (~74 MiB Q4_K BO -> ~2.1 ms/draft!)
        mtp.draft_vocab_ids.clear();
        mtp.draft_vocab_size = 0;
        const char* dv_env = std::getenv("FLM_QWEN4_MTP_DRAFT_VOCAB");
        const bool force_full_vocab = (dv_env != nullptr && (std::string(dv_env) == "full" || std::string(dv_env) == "FULL"));
        if (!force_full_vocab && st.has_tensor("model.mtp.draft_lm_head.weight") && st.has_tensor("model.mtp.draft_vocab_ids")) {
            buffer<u8> w_dlm, raw_ids;
            st.load_weights(w_dlm, "model.mtp.draft_lm_head.weight");
            st.load_weights(raw_ids, "model.mtp.draft_vocab_ids");
            const size_t n_ids = raw_ids.size() / sizeof(int32_t);
            if (n_ids >= 1024 && (n_ids % 1024 == 0) && w_dlm.size() > 0) {
                mtp.draft_vocab_ids.resize(n_ids);
                std::memcpy(mtp.draft_vocab_ids.data(), raw_ids.data(), n_ids * sizeof(int32_t));
                const size_t dlm_bytes = ((w_dlm.size() + 4095ull) / 4096ull) * 4096ull;
                mtp.draft_lm_head_bo = mm8_app_manager->create_bo_buffer<u8>(dlm_bytes);
                qwen4_moe_desc::reorder_cpy_lm_head(
                    mtp.draft_lm_head_bo.data(), w_dlm.data(), w_dlm.size(), static_cast<int>(desc.D), flm_q4k, 4
                );
                mtp.draft_lm_head_bo.sync_to_device();
                mtp.draft_vocab_size = static_cast<int>(n_ids);
            }
        }

        const bool allow_mlock = !spec_env_enabled("FLM_QWEN4_NO_MLOCK");
        spec_pin_buf(mtp.eh_proj_bf16.data(), mtp.eh_proj_bf16.size() * sizeof(uint16_t), allow_mlock);
        spec_drop_cache(mtp_path);

        mtp.loaded = true;
    } catch (const std::exception& e) {
        header_print("warning", std::string("qwen4_moe_npu: failed to load mtp.q4nx, speculation disabled: ") + e.what());
        mtp.loaded = false;
    }
}

void qwen4_moe_npu::Impl::reset_mtp_state() {
    mtp.kv_len = 0;
    mtp.pos_base = 1;
    mtp.pending_ids.clear();
    mtp.pending_h.clear();
    mtp.last_h.clear();
    mtp.cycles = 0;
    mtp.total_drafted = 0;
    mtp.total_accepted = 0;
    mtp.total_committed = 0;
    mtp.draft_ms = 0.0;
    mtp.verify_ms = 0.0;
    mtp.prime_ms = 0.0;
    mtp.last_prime_us = 0;
    if (mtp.loaded) {
        std::fill(mtp.k_cache.begin(), mtp.k_cache.end(), static_cast<bf16>(0.0f));
        std::fill(mtp.v_cache.begin(), mtp.v_cache.end(), static_cast<bf16>(0.0f));
    }
}

void qwen4_moe_npu::Impl::record_trunk_hidden(const int* ids, const float* hyper_states, int seq_len) {
    if (!mtp.loaded || seq_len <= 0 || !ids || !hyper_states) return;
    const size_t hch = desc.hc_hidden_size;
    // Cap history to last 128 tokens so prompt memory stays <= 4 MB
    constexpr size_t MAX_HIST = 128;
    const int start = (seq_len > static_cast<int>(MAX_HIST)) ? (seq_len - static_cast<int>(MAX_HIST)) : 0;
    if (start > 0) {
        mtp.pending_ids.clear();
        mtp.pending_h.clear();
        mtp.pos_base += start;
    }
    for (int t = start; t < seq_len; ++t) {
        mtp.pending_ids.push_back(ids[t]);
        const float* src = hyper_states + static_cast<size_t>(t) * hch;
        mtp.pending_h.insert(mtp.pending_h.end(), src, src + hch);
    }
    while (mtp.pending_ids.size() > MAX_HIST) {
        mtp.pending_ids.erase(mtp.pending_ids.begin());
        mtp.pending_h.erase(mtp.pending_h.begin(), mtp.pending_h.begin() + static_cast<std::ptrdiff_t>(hch));
        mtp.pos_base += 1;
    }
    mtp.last_h.assign(
        hyper_states + static_cast<size_t>(seq_len - 1) * hch,
        hyper_states + static_cast<size_t>(seq_len) * hch
    );
}

bool qwen4_moe_npu::Impl::supports_speculation() const {
    return weights_loaded && mtp.loaded && has_npu_mm8 && has_npu_decode_layer && use_npu_lm_head_q4k &&
           !spec_env_enabled("FLM_DISABLE_SPECULATION");
}

std::string qwen4_moe_npu::Impl::speculation_stats() const {
    std::ostringstream oss;
    const double avg_tok = (mtp.cycles > 0) ? (static_cast<double>(mtp.total_committed) / static_cast<double>(mtp.cycles)) : 0.0;
    const double hit_pct = (mtp.total_drafted > 0) ? (100.0 * static_cast<double>(mtp.total_accepted) / static_cast<double>(mtp.total_drafted)) : 0.0;
    const double avg_d = (mtp.cycles > 0) ? (mtp.draft_ms / static_cast<double>(mtp.cycles)) : 0.0;
    const double avg_v = (mtp.cycles > 0) ? (mtp.verify_ms / static_cast<double>(mtp.cycles)) : 0.0;
    oss << "MTP speculation: " << mtp.cycles << " cycles, "
        << mtp.total_accepted << "/" << mtp.total_drafted << " drafts accepted ("
        << std::fixed << std::setprecision(1) << hit_pct << "%), "
        << std::setprecision(2) << avg_tok << " tok/cycle, avg draft="
        << std::setprecision(1) << avg_d << "ms verify=" << avg_v << "ms";
    return oss.str();
}

// ============================================================================
// MTP Draft Head Batch Step (blk.40 on stateless q4k_mm8.xclbin + VNNI MoE)
// ============================================================================

void qwen4_moe_npu::Impl::run_mtp_batch_mm8(
    const int* tokens,
    const float* h_prev,
    int T,
    int mtp_kv_pos0,
    int rope_pos0,
    float* h_out,
    float* embd_out
) {
    if (T < 1 || T > qwen4_mm8::MAX_TOK) {
        throw std::runtime_error("qwen4_mtp: batch size T must be 1..8");
    }
    const int D = static_cast<int>(desc.D);
    const int hc_count = static_cast<int>(desc.hc_count);
    const int hc_hidden = static_cast<int>(desc.hc_hidden_size);
    const int DQ = static_cast<int>(desc.DQ);
    const int DK = static_cast<int>(desc.DK);
    const int DV = static_cast<int>(desc.DV);
    const int DH = static_cast<int>(desc.DH);
    const int H = static_cast<int>(desc.num_heads);
    const int KVH = static_cast<int>(desc.num_kv_heads);
    const int RoPE_DIM = static_cast<int>(desc.RoPE_DIM);
    const int qkzg_dim = DQ + DK + DV + DQ;  // 9216
    const int inter = static_cast<int>(desc.intermediate_size);
    const int sh_inter = static_cast<int>(desc.shared_intermediate_size);

    // 1. Batched MTP fusion: e_norm = RMSNorm(embed(tok)), h_norm = RMSNorm(h_prev),
    //    res_hc[t, c] = eh_proj([e_norm[t] | h_norm[t, c]])
    static thread_local std::vector<float> tok_emb, e_norm, h_norm, eh_in_f32, res_hc;
    static thread_local std::vector<float> mixed, inject_w, block_out, attn_qkzg, attn_out;
    static thread_local std::vector<float> q_normed, k_normed, cos_h, sin_h;
    static thread_local std::vector<float> sh_ug, sh_h, router_logits, topk_w, probs;
    static thread_local std::vector<int> topk_ids, idx;
    static thread_local std::vector<uint16_t> eh_in_bf16;

    tok_emb.resize(static_cast<size_t>(T) * D);
    e_norm.resize(static_cast<size_t>(T) * D);
    h_norm.resize(static_cast<size_t>(T) * hc_hidden);
    eh_in_f32.resize(static_cast<size_t>(T) * hc_count * 2 * D);
    eh_in_bf16.resize(static_cast<size_t>(T) * hc_count * 2 * D);
    res_hc.resize(static_cast<size_t>(T) * hc_hidden);
    mixed.resize(static_cast<size_t>(T) * D);
    inject_w.resize(static_cast<size_t>(T) * hc_count);
    block_out.resize(static_cast<size_t>(T) * D);
    attn_qkzg.resize(static_cast<size_t>(T) * qkzg_dim);
    attn_out.resize(static_cast<size_t>(T) * DQ);
    q_normed.resize(DQ);
    k_normed.resize(DK);
    cos_h.resize(RoPE_DIM / 2);
    sin_h.resize(RoPE_DIM / 2);
    sh_ug.resize(static_cast<size_t>(T) * 2 * sh_inter);
    sh_h.resize(static_cast<size_t>(T) * sh_inter);
    router_logits.resize(static_cast<size_t>(T) * desc.num_experts);
    topk_ids.resize(static_cast<size_t>(T) * desc.num_activate_experts);
    topk_w.resize(static_cast<size_t>(T) * desc.num_activate_experts);
    probs.resize(desc.num_experts);
    idx.resize(desc.num_experts);

    for (int t = 0; t < T; ++t) {
        token_embedding.lookup_f32(tokens[t], tok_emb.data() + static_cast<size_t>(t) * D);
    }
    qwen4_avx512::rms_norm_1plus_avx512(e_norm.data(), tok_emb.data(), mtp.enorm.data(), T, D, D, desc.rms_norm_eps, false);
    qwen4_avx512::rms_norm_1plus_avx512(h_norm.data(), h_prev, mtp.hnorm.data(), T, hc_hidden, D, desc.rms_norm_eps, false);
    for (int t = 0; t < T; ++t) {
        const float* et = e_norm.data() + static_cast<size_t>(t) * D;
        const float* ht = h_norm.data() + static_cast<size_t>(t) * hc_hidden;
        for (int c = 0; c < hc_count; ++c) {
            float* row = eh_in_f32.data() + static_cast<size_t>(t * hc_count + c) * 2 * D;
            std::memcpy(row, et, static_cast<size_t>(D) * sizeof(float));
            std::memcpy(row + D, ht + static_cast<size_t>(c) * D, static_cast<size_t>(D) * sizeof(float));
        }
    }
    qwen4_avx512::convert_f32_to_bf16(eh_in_bf16.data(), eh_in_f32.data(), eh_in_f32.size());
    qwen4_avx512::bf16_gemm_dpbf16(res_hc.data(), eh_in_bf16.data(), mtp.eh_proj_bf16.data(), T * hc_count, 2 * D, D);

    // 2. Attention HC mix -> q4k_mm8 QKV+Gate -> RoPE + Host KV cache + AVX512 GQA -> q4k_mm8 O -> HC inject
    run_hc_mix(mixed.data(), inject_w.data(), res_hc.data(), mtp.layer.attn_hc, T);
    mm8_runner.gemm_f32(
        attn_qkzg.data(), mixed.data(), T, qkzg_dim, qkzg_dim, D, D, qkzg_dim,
        mtp.dense_bo, mtp.bo_attn_q_off
    );

    const float inv_sqrt_dh = 1.0f / std::sqrt(static_cast<float>(DH));
    for (int t = 0; t < T; ++t) {
        const float* row = attn_qkzg.data() + static_cast<size_t>(t) * qkzg_dim;
        const float* q_raw = row;
        const float* k_raw = row + DQ;
        const float* v_raw = row + DQ + DK;
        const float* g_raw = row + DQ + DK + DV;
        const int kv_pos = mtp_kv_pos0 + t;
        const int rope_pos = rope_pos0 + t;

        qwen4_cpu::qwen4_rms_norm_1plus(q_normed.data(), q_raw, mtp.layer.attn_q_norm.data(), 1, DQ, DH, desc.rms_norm_eps, true);
        qwen4_cpu::qwen4_rms_norm_1plus(k_normed.data(), k_raw, mtp.layer.attn_k_norm.data(), 1, DK, DH, desc.rms_norm_eps, true);
        qwen4_cpu::compute_rope_cos_sin(cos_h.data(), sin_h.data(), rope_pos, desc.inv_freq.data(), RoPE_DIM);
        qwen4_cpu::apply_partial_rope_f32(q_normed.data(), H, DH, RoPE_DIM, cos_h.data(), sin_h.data());
        qwen4_cpu::apply_partial_rope_f32(k_normed.data(), KVH, DH, RoPE_DIM, cos_h.data(), sin_h.data());

        qwen4_prefill_cpu::f32_to_bf16(mtp.k_cache.data() + static_cast<size_t>(kv_pos) * DK, k_normed.data(), DK);
        qwen4_prefill_cpu::f32_to_bf16(mtp.v_cache.data() + static_cast<size_t>(kv_pos) * DV, v_raw, DV);

        causal_gqa_bf16_avx512(
            attn_out.data() + static_cast<size_t>(t) * DQ,
            q_normed.data(), g_raw,
            mtp.k_cache.data(), mtp.v_cache.data(),
            kv_pos + 1, H, KVH, DH, DK, DV, inv_sqrt_dh
        );
    }

    mm8_runner.gemm_f32(
        block_out.data(), attn_out.data(), T, D, D, DQ, DQ, D,
        mtp.dense_bo, mtp.bo_attn_o_off
    );
    qwen4_avx512::qwen4_gated_residual_inject_avx512(res_hc.data(), block_out.data(), inject_w.data(), T, D, hc_count);

    // 3. MLP HC mix -> Router + Shared Expert (q4k_mm8) + Routed Experts (AVX512-VNNI) -> HC inject
    run_hc_mix(mixed.data(), inject_w.data(), res_hc.data(), mtp.layer.mlp_hc, T);
    linear_f32_batch_avx512(router_logits.data(), mixed.data(), mtp.layer.moe_router.data(), T, D, desc.num_experts);
    for (int t = 0; t < T; ++t) {
        const float* rl = router_logits.data() + static_cast<size_t>(t) * desc.num_experts;
        float mx = rl[0];
        for (int e = 1; e < desc.num_experts; ++e) mx = std::max(mx, rl[e]);
        float denom = 0.0f;
        for (int e = 0; e < desc.num_experts; ++e) { probs[e] = std::exp(rl[e] - mx); denom += probs[e]; }
        for (int e = 0; e < desc.num_experts; ++e) probs[e] /= denom;
        std::iota(idx.begin(), idx.end(), 0);
        std::partial_sort(idx.begin(), idx.begin() + desc.num_activate_experts, idx.end(),
                          [&](int a, int b) { return (probs[a] != probs[b]) ? (probs[a] > probs[b]) : (a < b); });
        float sw = 0.0f;
        for (int k = 0; k < desc.num_activate_experts; ++k) {
            topk_ids[t * desc.num_activate_experts + k] = idx[k];
            topk_w[t * desc.num_activate_experts + k] = probs[idx[k]];
            sw += probs[idx[k]];
        }
        if (desc.norm_topk_prob && sw > 0.0f) {
            for (int k = 0; k < desc.num_activate_experts; ++k) topk_w[t * desc.num_activate_experts + k] /= sw;
        }
    }

    mm8_runner.gemm_f32(
        sh_ug.data(), mixed.data(), T, 2 * sh_inter, 2 * sh_inter, D, D, 2 * sh_inter,
        mtp.dense_bo, mtp.bo_sh_ug_off
    );
    for (int t = 0; t < T; ++t) {
        const float* u = sh_ug.data() + static_cast<size_t>(t) * 2 * sh_inter;
        const float* g = u + sh_inter;
        float* h = sh_h.data() + static_cast<size_t>(t) * sh_inter;
        for (int i = 0; i < sh_inter; ++i) h[i] = u[i] * qwen4_cpu::silu_f32(g[i]);
    }
    mm8_runner.gemm_f32(
        block_out.data(), sh_h.data(), T, D, D, sh_inter, sh_inter, D,
        mtp.dense_bo, mtp.bo_sh_dn_off
    );
    for (int t = 0; t < T; ++t) {
        const float* mt = mixed.data() + static_cast<size_t>(t) * D;
        float sh_dot = 0.0f;
        for (int d = 0; d < D; ++d) sh_dot += mt[d] * mtp.layer.moe_shared_gate_inp[d];
        const float sh_scale = qwen4_cpu::sigmoid_f32(sh_dot);
        float* bo = block_out.data() + static_cast<size_t>(t) * D;
        for (int d = 0; d < D; ++d) bo[d] *= sh_scale;
    }

    if (mtp.routed_q3.valid()) {
        static thread_local qwen4_vnni::GroupedMoEPlan mtp_plan;
        mtp_plan.prepare(mixed.data(), topk_ids.data(), topk_w.data(), T, D, desc.num_experts, desc.num_activate_experts);
        qwen4_vnni::run_q3_a64_range(mtp_plan, mixed.data(), mtp.routed_q3, D, inter, 0, mtp_plan.num_tasks());
        mtp_plan.accumulate_into(block_out.data());
    } else {
        qwen4_vnni::moe_routed_grouped_vnni_f32(
            block_out.data(), mixed.data(), topk_ids.data(), topk_w.data(),
            mtp.routed_exps.data(),
            0,
            mtp.routed_down_off,
            desc.size_per_expert,
            T, D, inter, desc.num_experts, desc.num_activate_experts
        );
    }
    qwen4_avx512::qwen4_gated_residual_inject_avx512(res_hc.data(), block_out.data(), inject_w.data(), T, D, hc_count);

    // 4. Save res_hc for next MTP step & optionally project through hc_head -> embd_out
    if (h_out) {
        std::memcpy(h_out, res_hc.data(), static_cast<size_t>(T) * hc_hidden * sizeof(float));
    }
    if (embd_out) {
        run_hc_mix(embd_out, nullptr, res_hc.data(), mtp.hc_head, T);
    }
}

void qwen4_moe_npu::Impl::draft_eval_logits(
    const float* embd,
    std::vector<bf16>& logits_out,
    const int*& vocab_map_out,
    int& vocab_len_out
) {
    // Prefer multilingual frequency-ordered top-64K draft LM head (~2.1 ms vs 8.2 ms) when present in mtp.q4nx!
    if (mtp.draft_vocab_size > 0 && mtp.draft_lm_head_bo.size() > 0) {
        const int m_log = mtp.draft_vocab_size;
        const int m_pad = ((m_log + 1023) / 1024) * 1024;
        logits_out.resize(m_log);
        mm8_runner.gemm_bf16(
            logits_out.data(), embd, 1, m_pad, m_log, static_cast<int>(desc.D),
            static_cast<int>(desc.D), m_log, mtp.draft_lm_head_bo, 0
        );
        vocab_map_out = mtp.draft_vocab_ids.data();
        vocab_len_out = m_log;
        return;
    }

    // Fallback: full 248,320 vocab (or numeric FLM_QWEN4_MTP_DRAFT_VOCAB override) on q4k_mm8.xclbin
    const int draft_vocab_env = spec_env_int("FLM_QWEN4_MTP_DRAFT_VOCAB", 0);
    const int m_log = (draft_vocab_env > 0 && draft_vocab_env < static_cast<int>(desc.vocab_size))
                          ? draft_vocab_env
                          : static_cast<int>(desc.vocab_size);
    const int m_pad = ((m_log + 1023) / 1024) * 1024;
    logits_out.resize(m_log);
    mm8_runner.gemm_bf16(
        logits_out.data(), embd, 1, m_pad, m_log, static_cast<int>(desc.D),
        static_cast<int>(desc.D), m_log, lm_head_weights_bo, 0
    );
    vocab_map_out = nullptr;
    vocab_len_out = m_log;
}

// ============================================================================
// Hybrid Batch-K Verify (`q4k_mm8` + AVX512-VNNI MoE + Exact Rollback)
// ============================================================================

void qwen4_moe_npu::Impl::verify_batch_k(
    const std::vector<int>& tokens,
    std::vector<bf16>& logits_out,
    std::vector<float>& h_trunk_out,
    int& out_accepted_count,
    const std::function<int(const std::vector<bf16>&)>& decide_accept
) {
    const int K = static_cast<int>(tokens.size());
    const int D = static_cast<int>(desc.D);
    const int hc_count = static_cast<int>(desc.hc_count);
    const int hc_hidden = static_cast<int>(desc.hc_hidden_size);
    const int past_len = current_context_length;
    const bool use_sigmoid_gate = (desc.output_gate_type == "sigmoid");

    using vclk = std::chrono::steady_clock;
    static const bool vprof = spec_env_enabled("FLM_QWEN4_PROFILE");
    double t_hc = 0.0, t_mm8 = 0.0, t_gdn = 0.0, t_attn = 0.0, t_vnni = 0.0, t_lm8 = 0.0, t_rb = 0.0, t_ple = 0.0;
    auto vms = [](vclk::time_point a) { return std::chrono::duration<double, std::milli>(vclk::now() - a).count(); };

    // Ensure host states are coherent with NPU BOs before hybrid batch verify
    if (npu_state_dirty) {
        sync_npu_bos_to_host_states();
    }

    // Lazily allocate DeltaNet rollback backup [num_layers] (60 MB total across 30 linear layers)
    if (verify_S_backup.size() != desc.num_hidden_layers) {
        verify_S_backup.resize(desc.num_hidden_layers);
        for (uint32_t i = 0; i < desc.num_hidden_layers; ++i) {
            if (!desc.is_attn_layer(static_cast<int>(i))) {
                verify_S_backup[i].resize(delta_states[i].S.size());
            }
        }
    }

    // Per-layer rollback history for DeltaNet conv_state & replay inputs
    struct LinReplay {
        std::vector<std::vector<float>> conv_after;  // [K][3 * Linear_DQKV]
        std::vector<float> k_normed;                 // [K * Linear_DK]
        std::vector<float> v_vals;                   // [K * Linear_DV]
        std::vector<float> beta_vals;                // [K * HV]
        std::vector<float> decay_vals;               // [K * HV]
    };
    std::vector<LinReplay> lin_replays(desc.num_hidden_layers);

    // PLE per-token state snapshots for exact rollback + early async NVMe prefetch BEFORE Layer 0!
    std::vector<std::vector<float>> ple_conv_after;
    std::vector<std::vector<int64_t>> ple_ctx_after;
    std::vector<int64_t> prefetched_ple_ngrams;
    int ple_lid = -1;
    if (ngram_table.valid()) {
        for (uint32_t lid = 0; lid < desc.num_hidden_layers; ++lid) {
            const auto& L = layers[lid];
            if (L.ple.enabled) {
                ple_lid = static_cast<int>(lid);
                ple_ctx_after.resize(K);
                prefetched_ple_ngrams.reserve(static_cast<size_t>(K) * L.ple.hasher.ngram_heads);
                std::vector<int64_t> single_ngrams;
                std::vector<int64_t> cur_ctx = ple_states[lid].token_ctx;
                for (int t = 0; t < K; ++t) {
                    std::vector<int64_t> single_id = {static_cast<int64_t>(tokens[t])};
                    std::vector<int64_t> next_ctx;
                    L.ple.hasher.compute_ids(single_ngrams, cur_ctx, single_id, &next_ctx);
                    cur_ctx = std::move(next_ctx);
                    ple_ctx_after[t] = cur_ctx;
                    prefetched_ple_ngrams.insert(prefetched_ple_ngrams.end(), single_ngrams.begin(), single_ngrams.end());
                }
                ple_states[lid].token_ctx = std::move(cur_ctx);
                // Issue parallel MADV_WILLNEED for all K*8 n-gram rows NOW so NVMe fetches overlap with Layer 0!
                ngram_table.prefetch(prefetched_ple_ngrams.data(), prefetched_ple_ngrams.size());
                break;
            }
        }
    }

    // QSA indexer rollback backup (for full-attention layers)
    std::vector<qwen4_cpu::QSAIndexerState> qsa_backup(desc.num_hidden_layers);

    // 1. Embeddings -> 4-stream hyper_states [K, hc_hidden]
    std::vector<float> hyper_states(static_cast<size_t>(K) * hc_hidden);
    std::vector<float> tok_emb(D);
    for (int t = 0; t < K; ++t) {
        token_embedding.lookup_f32(tokens[t], tok_emb.data());
        float* ht = hyper_states.data() + static_cast<size_t>(t) * hc_hidden;
        for (int c = 0; c < hc_count; ++c) {
            std::memcpy(ht + static_cast<size_t>(c) * D, tok_emb.data(), static_cast<size_t>(D) * sizeof(float));
        }
    }

    // Reusable working buffers across all 40 layers
    std::vector<float> mixed(static_cast<size_t>(K) * D);
    std::vector<float> inject_w(static_cast<size_t>(K) * hc_count);
    std::vector<float> block_out(static_cast<size_t>(K) * D);
    std::vector<float> lin_qkv_gate(static_cast<size_t>(K) * (desc.Linear_DQKV + desc.Linear_DV));
    std::vector<float> attn_qkzg(static_cast<size_t>(K) * (desc.DQ + desc.DK + desc.DV + desc.DQ));
    std::vector<float> sh_ug(static_cast<size_t>(K) * 2 * desc.shared_intermediate_size);
    std::vector<float> sh_h(static_cast<size_t>(K) * desc.shared_intermediate_size);

    for (uint32_t lid = 0; lid < desc.num_hidden_layers; ++lid) {
        const auto& L = layers[lid];
        const size_t bo_delta = (lid < layer_bo_offset_delta.size()) ? layer_bo_offset_delta[lid] : 0;

        // 1a. Optional Layer 1 PLE (ONE batched prepare_ple_kv + finish_ple_layer for all K tokens,
        //     with exact per-token conv_state & token_ctx rollback snapshots!)
        if (L.ple.enabled && ngram_table.valid() && static_cast<int>(lid) == ple_lid) {
            const auto tp_ple = vclk::now();
            ple_conv_after.resize(K);
            std::vector<float> ple_embeds(static_cast<size_t>(K) * desc.ple_embed_dim);
            std::vector<float> ple_delta(static_cast<size_t>(K) * hc_hidden);
            ngram_table.lookup_batch(prefetched_ple_ngrams.data(), K, L.ple.hasher.ngram_heads, ple_embeds.data());
            run_ple_layer(ple_delta.data(), hyper_states.data(), ple_embeds.data(), L.ple, ple_states[lid].conv_state.data(), K);
            const size_t total_elems = static_cast<size_t>(K) * hc_hidden;
            for (size_t i = 0; i < total_elems; ++i) hyper_states[i] += ple_delta[i];
            const size_t state_rows = ple_states[lid].conv_state.size() / static_cast<size_t>(hc_hidden);
            for (int t = 0; t < K; ++t) {
                if (state_rows > 0) {
                    const float* src = dec_ple_full.data() + static_cast<size_t>(t + 1) * hc_hidden;
                    ple_conv_after[t].assign(src, src + state_rows * hc_hidden);
                } else {
                    ple_conv_after[t].clear();
                }
            }
            if (vprof) t_ple += vms(tp_ple);
        }

        // 1b. Attention / Linear HC mix for all K tokens at once
        {
            const auto tp = vclk::now();
            run_hc_mix(mixed.data(), inject_w.data(), hyper_states.data(), L.attn_hc, K);
            if (vprof) t_hc += vms(tp);
        }

        // 1c. Sequence Mixer (Linear DeltaNet vs Full Attention)
        if (!L.is_attn) {
            const int conv_dim = static_cast<int>(desc.Linear_DQKV);
            const int value_dim = static_cast<int>(desc.Linear_DV);
            const int key_dim = static_cast<int>(desc.Linear_DQ);
            const int HK = static_cast<int>(desc.linear_num_qk_heads);
            const int HV = static_cast<int>(desc.linear_num_v_heads);
            const int d_k = static_cast<int>(desc.linear_qk_head_dim);
            const int d_v = static_cast<int>(desc.linear_v_head_dim);
            const int K_conv = static_cast<int>(desc.conv_kernel_size);
            const int conv_state_len = K_conv - 1;
            const int group_ratio = HV / HK;

            // Fused [qkv (8192) | gate (4096)] = 12288 x 2048 on NPU q4k_mm8 OVERLAPPED with CPU alpha/beta projections!
            const int qkvg_dim = conv_dim + value_dim;
            std::vector<float> a_raw(static_cast<size_t>(K) * HV);
            std::vector<float> b_raw(static_cast<size_t>(K) * HV);
            {
                const auto tp = vclk::now();
                auto h_qkv = mm8_runner.start_gemm_f32_single(
                    mixed.data(), K, qkvg_dim, qkvg_dim, D, D, qkvg_dim,
                    npu_proj_weights[lid], desc.get_linear_qkv_offset() - bo_delta
                );
                linear_f32_batch_avx512(a_raw.data(), mixed.data(), L.lin_alpha_proj.data(), K, D, HV);
                linear_f32_batch_avx512(b_raw.data(), mixed.data(), L.lin_beta_proj.data(), K, D, HV);
                mm8_runner.finish_gemm_f32_single(lin_qkv_gate.data(), h_qkv);
                if (vprof) t_mm8 += vms(tp);
            }
            const auto tp_gdn = vclk::now();

            auto& st = delta_states[lid];
            auto& rep = lin_replays[lid];
            rep.conv_after.resize(K);
            rep.k_normed.resize(static_cast<size_t>(K) * key_dim);
            rep.v_vals.resize(static_cast<size_t>(K) * value_dim);
            rep.beta_vals.resize(static_cast<size_t>(K) * HV);
            rep.decay_vals.resize(static_cast<size_t>(K) * HV);

            std::vector<float> normed_out(static_cast<size_t>(K) * value_dim);
            std::vector<float> full_qkv(static_cast<size_t>(K_conv) * conv_dim);
            std::vector<float> conv_out(conv_dim);
            std::vector<float> q_normed_all(static_cast<size_t>(K) * key_dim);
            const float q_scale = 1.0f / std::sqrt(static_cast<float>(d_k));

            // Phase A: conv1d + SiLU + L2 norm for all K tokens (small L1-resident vectors)
            for (int t = 0; t < K; ++t) {
                const float* qkv_t = lin_qkv_gate.data() + static_cast<size_t>(t) * qkvg_dim;

                std::memcpy(full_qkv.data(), st.conv_state.data(), static_cast<size_t>(conv_state_len) * conv_dim * sizeof(float));
                std::memcpy(full_qkv.data() + static_cast<size_t>(conv_state_len) * conv_dim, qkv_t, static_cast<size_t>(conv_dim) * sizeof(float));
                std::memcpy(st.conv_state.data(), full_qkv.data() + static_cast<size_t>(conv_dim), static_cast<size_t>(conv_state_len) * conv_dim * sizeof(float));
                rep.conv_after[t] = st.conv_state;

                // AVX-512 vectorized causal conv1d + fast SiLU over conv_dim (8192) channels
                {
                    const float* f0 = full_qkv.data();
                    const float* f1 = f0 + conv_dim;
                    const float* f2 = f0 + 2 * conv_dim;
                    const float* f3 = f0 + 3 * conv_dim;
                    int ch = 0;
#if defined(__AVX512F__)
                    // Note: L.lin_conv1d is [conv_dim, 4] interleaved; gather 16 channels cleanly via 4-stride load
                    for (; ch + 16 <= conv_dim; ch += 16) {
                        alignas(64) float acc_buf[16];
                        for (int j = 0; j < 16; ++j) {
                            const float* wch = L.lin_conv1d.data() + static_cast<size_t>(ch + j) * K_conv;
                            acc_buf[j] = wch[0] * f0[ch + j] + wch[1] * f1[ch + j] +
                                         wch[2] * f2[ch + j] + wch[3] * f3[ch + j];
                        }
                        __m512 v = _mm512_load_ps(acc_buf);
                        __m512 sig = qwen4_avx512::detail::sigmoid_ps_fast(v);
                        _mm512_storeu_ps(conv_out.data() + ch, _mm512_mul_ps(v, sig));
                    }
#endif
                    for (; ch < conv_dim; ++ch) {
                        const float* wch = L.lin_conv1d.data() + static_cast<size_t>(ch) * K_conv;
                        float acc = wch[0] * f0[ch] + wch[1] * f1[ch] + wch[2] * f2[ch] + wch[3] * f3[ch];
                        conv_out[ch] = qwen4_cpu::silu_f32(acc);
                    }
                }

                float* q_norm_t = q_normed_all.data() + static_cast<size_t>(t) * key_dim;
                float* k_norm_t = rep.k_normed.data() + static_cast<size_t>(t) * key_dim;
                for (int hk = 0; hk < HK; ++hk) {
                    const float* qh = conv_out.data() + hk * d_k;
                    const float* kh = conv_out.data() + key_dim + hk * d_k;
                    float q_sq = 0.0f, k_sq = 0.0f;
                    for (int d = 0; d < d_k; ++d) { q_sq += qh[d] * qh[d]; k_sq += kh[d] * kh[d]; }
                    const float q_inv = q_scale / std::sqrt(q_sq + 1e-6f);
                    const float k_inv = 1.0f / std::sqrt(k_sq + 1e-6f);
                    for (int d = 0; d < d_k; ++d) {
                        q_norm_t[hk * d_k + d] = qh[d] * q_inv;
                        k_norm_t[hk * d_k + d] = kh[d] * k_inv;
                    }
                }
                const float* v_t = conv_out.data() + 2 * key_dim;
                std::memcpy(rep.v_vals.data() + static_cast<size_t>(t) * value_dim, v_t, static_cast<size_t>(value_dim) * sizeof(float));

                for (int hv = 0; hv < HV; ++hv) {
                    const float neg_exp_a = L.lin_a_is_neg_exp ? L.lin_ssm_a[hv] : -std::exp(L.lin_ssm_a[hv]);
                    rep.beta_vals[static_cast<size_t>(t) * HV + hv] = qwen4_cpu::sigmoid_f32(b_raw[static_cast<size_t>(t) * HV + hv]);
                    rep.decay_vals[static_cast<size_t>(t) * HV + hv] = std::exp(neg_exp_a * qwen4_cpu::softplus_f32(a_raw[static_cast<size_t>(t) * HV + hv] + L.lin_ssm_dt[hv]));
                }
            }

            // Phase B: Head-outer L2-resident DeltaNet recurrence + post-(t=0) parallel S backup + gated RMSNorm!
            // Because verify_ids[0] (last_token) is ALWAYS accepted (a >= 1), snapshotting S AFTER t=0 means:
            //   - When a == 1 (common miss on K=2), rollback is a pure parallel memcpy with ZERO replay math!
            //   - Each head's S_hv is 64 KB (100% L2-resident across all K tokens -> 4x less DRAM traffic!).
            #pragma omp parallel for schedule(static) num_threads(qwen4_avx512::hc_decode_threads())
            for (int hv = 0; hv < HV; ++hv) {
                const int hk = hv / group_ratio;
                const size_t head_off = static_cast<size_t>(hv) * d_k * d_v;
                float* S_hv = st.S.data() + head_off;

                alignas(64) float oh[128];
                for (int t = 0; t < K; ++t) {
                    deltanet_step_head_avx512(
                        S_hv,
                        oh,
                        q_normed_all.data() + static_cast<size_t>(t) * key_dim + hk * d_k,
                        rep.k_normed.data() + static_cast<size_t>(t) * key_dim + hk * d_k,
                        rep.v_vals.data() + static_cast<size_t>(t) * value_dim + hv * d_v,
                        rep.decay_vals[static_cast<size_t>(t) * HV + hv],
                        rep.beta_vals[static_cast<size_t>(t) * HV + hv],
                        d_k, d_v
                    );
                    if (t == 0 && K > 1) {
                        std::memcpy(verify_S_backup[lid].data() + head_off, S_hv, static_cast<size_t>(d_k * d_v) * sizeof(float));
                    }
                    const float* z_hv = lin_qkv_gate.data() + static_cast<size_t>(t) * qkvg_dim + conv_dim + hv * d_v;
                    float* out_hv = normed_out.data() + static_cast<size_t>(t) * value_dim + hv * d_v;
                    float sq = 0.0f;
                    for (int d = 0; d < d_v; ++d) sq += oh[d] * oh[d];
                    const float inv_rms = 1.0f / std::sqrt(sq / static_cast<float>(d_v) + desc.rms_norm_eps);
                    for (int d = 0; d < d_v; ++d) {
                        const float gate = use_sigmoid_gate ? qwen4_cpu::sigmoid_f32(z_hv[d]) : qwen4_cpu::silu_f32(z_hv[d]);
                        out_hv[d] = (oh[d] * inv_rms) * L.lin_ssm_norm[d] * gate;
                    }
                }
            }

            if (vprof) t_gdn += vms(tp_gdn);
            // ssm_out (2048 x 4096) via NPU q4k_mm8!
            {
                const auto tp = vclk::now();
                mm8_runner.gemm_f32(
                    block_out.data(), normed_out.data(), K, D, D, value_dim, value_dim, D,
                    npu_rope_ssm_weights[lid], desc.get_linear_o_offset()
                );
                if (vprof) t_mm8 += vms(tp);
            }
        } else {
            const int DQ = static_cast<int>(desc.DQ);
            const int DK = static_cast<int>(desc.DK);
            const int DV = static_cast<int>(desc.DV);
            const int DH = static_cast<int>(desc.DH);
            const int H = static_cast<int>(desc.num_heads);
            const int KVH = static_cast<int>(desc.num_kv_heads);
            const int RoPE_DIM = static_cast<int>(desc.RoPE_DIM);
            const int qkzg_dim = DQ + DK + DV + DQ;  // 9216 contiguous!

            // Fused [q (4096) | k (512) | v (512) | gate (4096)] = 9216 x 2048 in ONE NPU q4k_mm8 call!
            {
                const auto tp = vclk::now();
                mm8_runner.gemm_f32(
                    attn_qkzg.data(), mixed.data(), K, qkzg_dim, qkzg_dim, D, D, qkzg_dim,
                    npu_proj_weights[lid], desc.get_attn_q_offset() - bo_delta
                );
                if (vprof) t_mm8 += vms(tp);
            }

            const auto tp_attn = vclk::now();
            // Backup QSA indexer state (tiny)
            qsa_backup[lid] = qsa_states[lid];

            std::vector<float> attn_out(static_cast<size_t>(K) * DQ, 0.0f);
            std::vector<float> q_normed(DQ), k_normed(DK);
            std::vector<float> cos_h(RoPE_DIM / 2), sin_h(RoPE_DIM / 2);
            const float inv_sqrt_dh = 1.0f / std::sqrt(static_cast<float>(DH));

            for (int t = 0; t < K; ++t) {
                const float* row = attn_qkzg.data() + static_cast<size_t>(t) * qkzg_dim;
                const float* q_raw = row;
                const float* k_raw = row + DQ;
                const float* v_raw = row + DQ + DK;
                const float* g_raw = row + DQ + DK + DV;
                const int pos = past_len + t;

                qwen4_cpu::qwen4_rms_norm_1plus(q_normed.data(), q_raw, L.attn_q_norm.data(), 1, DQ, DH, desc.rms_norm_eps, true);
                qwen4_cpu::qwen4_rms_norm_1plus(k_normed.data(), k_raw, L.attn_k_norm.data(), 1, DK, DH, desc.rms_norm_eps, true);
                qwen4_cpu::compute_rope_cos_sin(cos_h.data(), sin_h.data(), pos, desc.inv_freq.data(), RoPE_DIM);
                qwen4_cpu::apply_partial_rope_f32(q_normed.data(), H, DH, RoPE_DIM, cos_h.data(), sin_h.data());
                qwen4_cpu::apply_partial_rope_f32(k_normed.data(), KVH, DH, RoPE_DIM, cos_h.data(), sin_h.data());

                qwen4_prefill_cpu::f32_to_bf16(k_caches[lid].data() + static_cast<size_t>(pos) * DK, k_normed.data(), DK);
                qwen4_prefill_cpu::f32_to_bf16(v_caches[lid].data() + static_cast<size_t>(pos) * DV, v_raw, DV);

                causal_gqa_bf16_avx512(
                    attn_out.data() + static_cast<size_t>(t) * DQ,
                    q_normed.data(), g_raw,
                    k_caches[lid].data(), v_caches[lid].data(),
                    pos + 1, H, KVH, DH, DK, DV, inv_sqrt_dh
                );
            }
            if (vprof) t_attn += vms(tp_attn);

            // attn_output (2048 x 4096) via NPU q4k_mm8!
            {
                const auto tp = vclk::now();
                mm8_runner.gemm_f32(
                    block_out.data(), attn_out.data(), K, D, D, DQ, DQ, D,
                    npu_proj_weights[lid], desc.get_attn_o_offset() - bo_delta
                );
                if (vprof) t_mm8 += vms(tp);
            }
        }

        // 1d. HC inject (attn/linear) + MLP HC mix
        {
            const auto tp = vclk::now();
            qwen4_avx512::qwen4_gated_residual_inject_avx512(hyper_states.data(), block_out.data(), inject_w.data(), K, D, hc_count);
            run_hc_mix(mixed.data(), inject_w.data(), hyper_states.data(), L.mlp_hc, K);
            if (vprof) t_hc += vms(tp);
        }

        // 1e. Sparse MoE block: ASYNC NPU x CPU OVERLAP!
        //     NPU runs sh_ug while CPU runs router + top-8 + first half of VNNI routed experts;
        //     NPU runs sh_down while CPU runs second half of VNNI routed experts!
        {
            const auto tp_moe = vclk::now();
            const int inter = static_cast<int>(desc.intermediate_size);
            const int sh_inter = static_cast<int>(desc.shared_intermediate_size);

            // Launch NPU sh_ug immediately (only needs `mixed`!)
            auto h_sh_ug = mm8_runner.start_gemm_f32_single(
                mixed.data(), K, 2 * sh_inter, 2 * sh_inter, D, D, 2 * sh_inter,
                npu_proj_weights[lid], desc.get_shexp_upgate_offset() - bo_delta
            );

            // While NPU executes sh_ug, CPU runs router + top-8 + GroupedMoEPlan + first half of routed experts!
            static thread_local std::vector<float> router_logits, topk_w, probs;
            static thread_local std::vector<int> topk_ids, idx;
            static thread_local qwen4_vnni::GroupedMoEPlan moe_plan;
            router_logits.resize(static_cast<size_t>(K) * desc.num_experts);
            topk_ids.resize(static_cast<size_t>(K) * desc.num_activate_experts);
            topk_w.resize(static_cast<size_t>(K) * desc.num_activate_experts);
            probs.resize(desc.num_experts);
            idx.resize(desc.num_experts);

            linear_f32_batch_avx512(router_logits.data(), mixed.data(), L.moe_router.data(), K, D, desc.num_experts);
            for (int t = 0; t < K; ++t) {
                const float* rl = router_logits.data() + static_cast<size_t>(t) * desc.num_experts;
                float mx = rl[0];
                for (int e = 1; e < desc.num_experts; ++e) mx = std::max(mx, rl[e]);
                float denom = 0.0f;
                for (int e = 0; e < desc.num_experts; ++e) { probs[e] = std::exp(rl[e] - mx); denom += probs[e]; }
                for (int e = 0; e < desc.num_experts; ++e) probs[e] /= denom;
                std::iota(idx.begin(), idx.end(), 0);
                std::partial_sort(idx.begin(), idx.begin() + desc.num_activate_experts, idx.end(),
                                  [&](int a, int b) { return (probs[a] != probs[b]) ? (probs[a] > probs[b]) : (a < b); });
                float sw = 0.0f;
                for (int k = 0; k < desc.num_activate_experts; ++k) {
                    topk_ids[t * desc.num_activate_experts + k] = idx[k];
                    topk_w[t * desc.num_activate_experts + k] = probs[idx[k]];
                    sw += probs[idx[k]];
                }
                if (desc.norm_topk_prob && sw > 0.0f) {
                    for (int k = 0; k < desc.num_activate_experts; ++k) topk_w[t * desc.num_activate_experts + k] /= sw;
                }
            }

            moe_plan.prepare(mixed.data(), topk_ids.data(), topk_w.data(), K, D, desc.num_experts, desc.num_activate_experts);
            const int n_tasks = moe_plan.num_tasks();
            const int mid = n_tasks / 2;
            const bool layer_is_q2 = (lid < moe_q2_experts.size() && moe_q2_experts[lid].valid());
            const bool layer_is_q3 = (!layer_is_q2 && lid < moe_q3_experts.size() && moe_q3_experts[lid].valid());
            const size_t up_off = desc.weight_desc[desc.lin_idx]->ffn_up_exps.offset;
            const size_t dn_off = desc.weight_desc[desc.lin_idx]->ffn_down_exps.offset;

            if (imatrix.active && lid < imatrix.up_gate_sq.size()) {
                double* ug_sq = imatrix.up_gate_sq[lid].data();
                for (int t = 0; t < K; ++t) {
                    const float* mt = mixed.data() + static_cast<size_t>(t) * D;
                    for (int d = 0; d < D; ++d) {
                        const double v = static_cast<double>(mt[d]);
                        ug_sq[d] += v * v;
                    }
                }
                if (lid == 0) imatrix.tokens_seen += static_cast<uint64_t>(K);
            }
            double* dn_imp = (imatrix.active && lid < imatrix.down_sq.size()) ? imatrix.down_sq[lid].data() : nullptr;

            if (layer_is_q2) {
                qwen4_vnni::run_q2_a32_range(moe_plan, mixed.data(), moe_q2_experts[lid], D, inter, 0, mid);
            } else if (layer_is_q3) {
                qwen4_vnni::run_q3_a64_range(moe_plan, mixed.data(), moe_q3_experts[lid], D, inter, 0, mid);
            } else {
                moe_plan.run_q4k_range(npu_proj_weights[lid].data(), up_off, dn_off, desc.size_per_expert, inter, 0, mid, dn_imp);
            }

            // Collect NPU sh_ug -> SiLU -> immediately launch NPU sh_down!
            mm8_runner.finish_gemm_f32_single(sh_ug.data(), h_sh_ug);
            for (int t = 0; t < K; ++t) {
                const float* u = sh_ug.data() + static_cast<size_t>(t) * 2 * sh_inter;
                const float* g = u + sh_inter;
                float* h = sh_h.data() + static_cast<size_t>(t) * sh_inter;
                for (int i = 0; i < sh_inter; ++i) h[i] = u[i] * qwen4_cpu::silu_f32(g[i]);
            }
            auto h_sh_dn = mm8_runner.start_gemm_f32_single(
                sh_h.data(), K, D, D, sh_inter, sh_inter, D,
                npu_proj_weights[lid], desc.get_shexp_down_offset() - bo_delta
            );

            // While NPU executes sh_down, CPU runs second half of routed experts!
            if (layer_is_q2) {
                qwen4_vnni::run_q2_a32_range(moe_plan, mixed.data(), moe_q2_experts[lid], D, inter, mid, n_tasks);
            } else if (layer_is_q3) {
                qwen4_vnni::run_q3_a64_range(moe_plan, mixed.data(), moe_q3_experts[lid], D, inter, mid, n_tasks);
            } else {
                moe_plan.run_q4k_range(npu_proj_weights[lid].data(), up_off, dn_off, desc.size_per_expert, inter, mid, n_tasks, dn_imp);
            }

            // Collect NPU sh_down -> apply sh_scale -> accumulate routed expert results!
            mm8_runner.finish_gemm_f32_single(block_out.data(), h_sh_dn);
            for (int t = 0; t < K; ++t) {
                const float* mt = mixed.data() + static_cast<size_t>(t) * D;
                float sh_dot = 0.0f;
                for (int d = 0; d < D; ++d) sh_dot += mt[d] * L.moe_shared_gate_inp[d];
                const float sh_scale = qwen4_cpu::sigmoid_f32(sh_dot);
                float* bo = block_out.data() + static_cast<size_t>(t) * D;
                for (int d = 0; d < D; ++d) bo[d] *= sh_scale;
            }
            moe_plan.accumulate_into(block_out.data());
            if (vprof) t_vnni += vms(tp_moe);
        }

        // 1f. HC inject (MoE)
        {
            const auto tp = vclk::now();
            qwen4_avx512::qwen4_gated_residual_inject_avx512(hyper_states.data(), block_out.data(), inject_w.data(), K, D, hc_count);
            if (vprof) t_hc += vms(tp);
        }
    }

    // Save trunk hyper-states [K, hc_hidden] BEFORE final_hc_mixer for MTP catch-up!
    h_trunk_out = std::move(hyper_states);

    // 2. Final HC mixer + Batch-K lm_head8 on NPU q4k_mm8 (~10.6 ms for ALL K tokens!)
    std::vector<float> final_hidden(static_cast<size_t>(K) * D);
    {
        const auto tp = vclk::now();
        run_hc_mix(final_hidden.data(), nullptr, h_trunk_out.data(), final_hc_mixer, K);
        if (vprof) t_hc += vms(tp);
    }

    logits_out.resize(static_cast<size_t>(K) * desc.vocab_size);
    {
        const auto tp = vclk::now();
        mm8_runner.gemm_bf16(
            logits_out.data(), final_hidden.data(), K,
            static_cast<int>(desc.vocab_size_padded), static_cast<int>(desc.vocab_size),
            D, D, static_cast<int>(desc.vocab_size), lm_head_weights_bo, 0
        );
        if (vprof) t_lm8 += vms(tp);
    }

    // 3. Decide exact accepted count `a` in [1..K] and perform exact state commit/rollback!
    const auto tp_rb = vclk::now();
    const int a = decide_accept(logits_out);
    out_accepted_count = a;

    // Roll back PLE if a < K
    if (ple_lid >= 0 && a < K) {
        ple_states[ple_lid].conv_state = ple_conv_after[a - 1];
        ple_states[ple_lid].token_ctx = ple_ctx_after[a - 1];
    }

    // Roll back DeltaNet S & conv_state if a < K (restore post-(t=0) snapshot in parallel + replay ONLY 1..a-1!)
    if (a < K) {
        const int key_dim = static_cast<int>(desc.Linear_DQ);
        const int value_dim = static_cast<int>(desc.Linear_DV);
        const int HK = static_cast<int>(desc.linear_num_qk_heads);
        const int HV = static_cast<int>(desc.linear_num_v_heads);
        const int d_k = static_cast<int>(desc.linear_qk_head_dim);
        const int d_v = static_cast<int>(desc.linear_v_head_dim);
        const int group_ratio = HV / HK;

        for (uint32_t lid = 0; lid < desc.num_hidden_layers; ++lid) {
            if (!desc.is_attn_layer(static_cast<int>(lid))) {
                auto& st = delta_states[lid];
                const auto& rep = lin_replays[lid];
                st.conv_state = rep.conv_after[a - 1];
                #pragma omp parallel for schedule(static) num_threads(qwen4_avx512::hc_decode_threads())
                for (int hv = 0; hv < HV; ++hv) {
                    const int hk = hv / group_ratio;
                    const size_t head_off = static_cast<size_t>(hv) * d_k * d_v;
                    float* S_hv = st.S.data() + head_off;
                    std::memcpy(S_hv, verify_S_backup[lid].data() + head_off, static_cast<size_t>(d_k * d_v) * sizeof(float));
                    for (int t = 1; t < a; ++t) {
                        deltanet_step_head_avx512(
                            S_hv, nullptr, nullptr,
                            rep.k_normed.data() + static_cast<size_t>(t) * key_dim + hk * d_k,
                            rep.v_vals.data() + static_cast<size_t>(t) * value_dim + hv * d_v,
                            rep.decay_vals[static_cast<size_t>(t) * HV + hv],
                            rep.beta_vals[static_cast<size_t>(t) * HV + hv],
                            d_k, d_v
                        );
                    }
                }
            } else {
                // Zero discarded KV rows past past_len + a
                const size_t zero_rows = static_cast<size_t>(K - a);
                std::memset(k_caches[lid].data() + static_cast<size_t>(past_len + a) * desc.DK, 0, zero_rows * desc.DK * sizeof(bf16));
                std::memset(v_caches[lid].data() + static_cast<size_t>(past_len + a) * desc.DV, 0, zero_rows * desc.DV * sizeof(bf16));
                qsa_states[lid] = std::move(qsa_backup[lid]);
            }
        }
    }

    if (vprof) {
        t_rb = vms(tp_rb);
        if (mtp.cycles < 10 || (mtp.cycles % 5 == 0)) {
            std::cerr << "[QWEN4_VERIFY K=" << K << " a=" << a << "] "
                      << "mm8=" << t_mm8 << "ms vnni=" << t_vnni << "ms hc=" << t_hc
                      << "ms gdn=" << t_gdn << "ms attn=" << t_attn << "ms lm8=" << t_lm8
                      << "ms ple=" << t_ple << "ms rb=" << t_rb << "ms" << std::endl;
        }
    }

    current_context_length += a;
    general_token_idx += a;
    host_state_dirty = true;
    npu_state_dirty = false;
}

// ============================================================================
// Main Speculate Entrypoint (`causal_lm::speculate`)
// ============================================================================

std::vector<int> qwen4_moe_npu::Impl::speculate(int last_token, int max_draft) {
    mtp.last_prime_us = 0;
    if (!supports_speculation() || max_draft < 1 || mtp.last_h.empty()) {
        return {};
    }

    const char* env_k_str = std::getenv("FLM_QWEN4_MTP_DRAFT_K");
    const bool env_k_pinned = (env_k_str != nullptr && env_k_str[0] != '\0');
    const char* adapt_str = std::getenv("FLM_QWEN4_MTP_ADAPTIVE");
    const bool adaptive = adapt_str ? (std::string(adapt_str) != "0" && std::string(adapt_str) != "false")
                                    : !env_k_pinned;
    const int max_n_draft = adaptive
                                ? std::clamp(std::min(max_draft, 3), 1, 7)
                                : std::clamp(std::min(max_draft, spec_env_int("FLM_QWEN4_MTP_DRAFT_K", 2)), 1, 7);
    const int max_K = 1 + max_n_draft;

    // Require headroom under MAX_L and QSA indexer_budget (2048)
    if (current_context_length + max_K + 8 > static_cast<int>(MAX_L) ||
        current_context_length + max_K > static_cast<int>(desc.indexer_budget) ||
        mtp.kv_len + static_cast<int>(mtp.pending_ids.size()) + max_K + 8 > static_cast<int>(MAX_L)) {
        return {};
    }

    using clk = std::chrono::steady_clock;
    auto ms_since = [](clk::time_point t0) {
        return std::chrono::duration<double, std::milli>(clk::now() - t0).count();
    };
    static const bool prof = spec_env_enabled("FLM_QWEN4_PROFILE");
    const bool use_rejection = (!mtp.chooser && mtp.sampling.temperature > 1e-6f && mtp.sampling.top_k != 1);

    const size_t hch = desc.hc_hidden_size;

    // 1. Prime / Catch-up MTP KV cache in batches of up to 8 tokens via stateless q4k_mm8!
    //    For pending_ids[0..N-1], pair i uses (token = pending_ids[i+1], h_prev = pending_h[i]).
    const bool is_initial_prime = (mtp.kv_len == 0 && mtp.pending_ids.size() > 1);
    const auto tp0 = clk::now();
    if (mtp.pending_ids.size() >= 2) {
        const size_t n_pairs = mtp.pending_ids.size() - 1;
        size_t i = 0;
        while (i < n_pairs) {
            const int chunk = static_cast<int>(std::min<size_t>(qwen4_mm8::MAX_TOK, n_pairs - i));
            run_mtp_batch_mm8(
                mtp.pending_ids.data() + i + 1,
                mtp.pending_h.data() + i * hch,
                chunk, mtp.kv_len, mtp.pos_base + mtp.kv_len, nullptr, nullptr
            );
            mtp.kv_len += chunk;
            i += static_cast<size_t>(chunk);
        }
    }
    mtp.pending_ids.clear();
    mtp.pending_h.clear();
    if (is_initial_prime) {
        const double pms = ms_since(tp0);
        mtp.prime_ms += pms;
        mtp.last_prime_us = static_cast<uint64_t>(pms * 1000.0);
        if (prof) {
            std::cerr << "[QWEN4_MTP prime] kv_len=" << mtp.kv_len << " in " << pms << "ms" << std::endl;
        }
    }

    auto is_stop = [&](int tok) -> bool {
        for (int s : mtp.stop_tokens) if (s == tok) return true;
        return false;
    };

    // 2. Adaptive Confidence-Based Draft (`blk.40` + multilingual top-64K draft LM head!)
    const auto td0 = clk::now();
    std::vector<int> drafts;
    drafts.reserve(max_n_draft);
    std::vector<SparseDist> q_dists;
    if (use_rejection) q_dists.reserve(max_n_draft);
    std::vector<float> cur_h = mtp.last_h;
    std::vector<float> next_h(hch);
    std::vector<float> embd(desc.D);
    static thread_local std::vector<bf16> draft_logits;

    int cur_tok = last_token;
    const int draft_kv_base = mtp.kv_len;
    float conf_hist[8] = {};
    for (int s = 0; s < max_n_draft; ++s) {
        const int kv_pos = draft_kv_base + s;
        const int rope_pos = mtp.pos_base + kv_pos;
        run_mtp_batch_mm8(&cur_tok, cur_h.data(), 1, kv_pos, rope_pos, next_h.data(), embd.data());

        const int* vmap = nullptr;
        int vlen = 0;
        draft_eval_logits(embd.data(), draft_logits, vmap, vlen);

        int pred = 0;
        float conf = 0.0f;
        if (use_rejection) {
            SparseDist qd;
            build_sparse_dist_bf16(
                qd, draft_logits.data(), vlen, vmap,
                mtp.sampling.temperature, mtp.sampling.top_k, mtp.sampling.top_p
            );
            pred = sample_sparse_dist(qd, mtp.rng_state, &conf);
            q_dists.push_back(std::move(qd));
        } else {
            int best_i = 0;
            float best1 = static_cast<float>(draft_logits[0]);
            float best2 = -1e30f;
            for (int v = 1; v < vlen; ++v) {
                const float lv = static_cast<float>(draft_logits[v]);
                if (lv > best1) {
                    best2 = best1;
                    best1 = lv;
                    best_i = v;
                } else if (lv > best2) {
                    best2 = lv;
                }
            }
            pred = vmap ? vmap[best_i] : best_i;
            conf = best1 - best2;  // top-1 vs top-2 logit margin
        }

        drafts.push_back(pred);
        conf_hist[s] = conf;
        cur_tok = pred;
        cur_h.swap(next_h);

        // Stop drafting early if EOS predicted or if adaptive confidence indicates low odds of further acceptance!
        if (is_stop(pred)) break;
        if (adaptive) {
            if (use_rejection) {
                if (s == 0 && conf < 0.55f) break;                      // uncertain -> verify K=2
                if (s == 1 && (conf_hist[0] < 0.85f || conf < 0.85f)) break;  // normal -> verify K=3; very confident -> extend to K=4!
            } else {
                if (s == 0 && conf < 1.2f) break;                       // margin < 1.2 (~p1<0.77) -> verify K=2
                if (s == 1 && (conf_hist[0] < 3.0f || conf < 3.0f)) break;   // normal -> verify K=3; streak -> extend to K=4!
            }
        }
    }
    const int n_draft = static_cast<int>(drafts.size());
    const int K = 1 + n_draft;
    // Step s = 0 used exact (last_token, true trunk last_h), so KV row `draft_kv_base` is permanently valid!
    mtp.kv_len = draft_kv_base + 1;
    const double d_ms = ms_since(td0);

    // 3. Verify [last_token, draft[0], ..., draft[n_draft - 1]] in ONE hybrid batch-K pass!
    const auto tv0 = clk::now();
    std::vector<int> verify_ids;
    verify_ids.reserve(K);
    verify_ids.push_back(last_token);
    for (int d : drafts) verify_ids.push_back(d);

    std::vector<int> accepted;
    accepted.reserve(K);
    std::vector<float> row_f32;
    const int V = static_cast<int>(desc.vocab_size);

    auto decide_accept = [&](const std::vector<bf16>& logits_bf16) -> int {
        accepted.clear();
        if (use_rejection) {
            // Exact Leviathan et al. (2023) speculative rejection sampling (mathematically lossless target distribution!)
            SparseDist p_dist;
            for (int r = 0; r < K; ++r) {
                const bf16* row_b = logits_bf16.data() + static_cast<size_t>(r) * V;
                build_sparse_dist_bf16(
                    p_dist, row_b, V, nullptr,
                    mtp.sampling.temperature, mtp.sampling.top_k, mtp.sampling.top_p
                );
                if (r < n_draft) {
                    const int d_tok = drafts[r];
                    const float p_d = lookup_sparse_prob(p_dist, d_tok);
                    const float q_d = lookup_sparse_prob(q_dists[r], d_tok);
                    const float u = spec_rand_f32(mtp.rng_state);
                    if (q_d > 0.0f && u * q_d <= p_d) {
                        accepted.push_back(d_tok);
                        if (is_stop(d_tok)) return r + 1;
                        continue;
                    }
                    // Reject: sample exact correction token from norm(max(0, p - q))!
                    const int corr = sample_residual_dist(p_dist, q_dists[r], mtp.rng_state);
                    accepted.push_back(corr);
                    return r + 1;
                } else {
                    // Bonus token after all n_draft accepted!
                    const int bonus = sample_sparse_dist(p_dist, mtp.rng_state);
                    accepted.push_back(bonus);
                    return K;
                }
            }
            return K;
        }

        for (int r = 0; r < K; ++r) {
            const bf16* row_b = logits_bf16.data() + static_cast<size_t>(r) * V;
            int tok = 0;
            if (mtp.chooser) {
                row_f32.resize(V);
                for (int v = 0; v < V; ++v) row_f32[v] = static_cast<float>(row_b[v]);
                tok = mtp.chooser(r, row_f32.data(), V);
            } else {
                float best_v = static_cast<float>(row_b[0]);
                for (int v = 1; v < V; ++v) {
                    float lv = static_cast<float>(row_b[v]);
                    if (lv > best_v) { best_v = lv; tok = v; }
                }
            }
            accepted.push_back(tok);
            if (is_stop(tok)) {
                return r + 1;
            }
            if (r < n_draft && tok != drafts[r]) {
                return r + 1;
            }
        }
        return K;
    };

    std::vector<bf16> logits_bf16;
    std::vector<float> h_trunk_batch;
    int a = 1;
    verify_batch_k(verify_ids, logits_bf16, h_trunk_batch, a, decide_accept);
    const double v_ms = ms_since(tv0);

    // 4. Queue accepted trunk rows [0..a-1] so next cycle's catch-up updates MTP KV rows [draft_kv_base+1 .. draft_kv_base+a-1]
    //    with TRUE trunk hyper-states (and sets mtp.last_h = h_trunk_batch[a-1])!
    mtp.pending_ids.clear();
    mtp.pending_h.clear();
    for (int i = 0; i < a; ++i) {
        mtp.pending_ids.push_back(verify_ids[i]);
        const float* src = h_trunk_batch.data() + static_cast<size_t>(i) * hch;
        mtp.pending_h.insert(mtp.pending_h.end(), src, src + hch);
    }
    mtp.last_h.assign(
        h_trunk_batch.data() + static_cast<size_t>(a - 1) * hch,
        h_trunk_batch.data() + static_cast<size_t>(a) * hch
    );

    // Telemetry
    mtp.cycles += 1;
    mtp.total_drafted += static_cast<uint64_t>(n_draft);
    mtp.total_accepted += static_cast<uint64_t>(a - 1);
    mtp.total_committed += static_cast<uint64_t>(a);
    mtp.draft_ms += d_ms;
    mtp.verify_ms += v_ms;

    if (prof && (mtp.cycles <= 10 || (mtp.cycles % 5 == 0))) {
        const double tot = d_ms + v_ms;
        std::cerr << "[QWEN4_MTP cyc=" << mtp.cycles
                  << "] acc=" << (a - 1) << "/" << n_draft << " (commit=" << a << ")"
                  << " draft=" << d_ms << "ms verify=" << v_ms << "ms total=" << tot << "ms"
                  << " (" << (static_cast<double>(a) * 1000.0 / std::max(tot, 1e-3)) << " tok/s)"
                  << std::endl;
    }

    return accepted;
}

buffer<bf16> qwen4_moe_npu::Impl::run_chunk8_mm8_sequence(const std::vector<int>& ids) {
    if (ids.empty()) return logits_valid;
    std::vector<bf16> chunk_logits;
    std::vector<float> chunk_h;
    size_t pos = 0;
    while (pos < ids.size()) {
        const int T = static_cast<int>(std::min<size_t>(qwen4_mm8::MAX_TOK, ids.size() - pos));
        std::vector<int> chunk(ids.begin() + static_cast<std::ptrdiff_t>(pos),
                               ids.begin() + static_cast<std::ptrdiff_t>(pos + T));
        int a = T;
        verify_batch_k(chunk, chunk_logits, chunk_h, a, [T](const std::vector<bf16>&) { return T; });
        record_trunk_hidden(chunk.data(), chunk_h.data(), T);
        pos += static_cast<size_t>(T);
        if (pos == ids.size()) {
            const size_t V = desc.vocab_size;
            std::memcpy(
                reinterpret_cast<void*>(logits_valid.data()),
                chunk_logits.data() + static_cast<size_t>(T - 1) * V,
                V * sizeof(bf16)
            );
        }
    }
    return logits_valid;
}
