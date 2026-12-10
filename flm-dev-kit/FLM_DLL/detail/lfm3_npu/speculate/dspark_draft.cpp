// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.

/// \file dspark_draft.cpp
/// \brief Load DSpark weights and run context projection, block attention and the Markov head.
#include "dspark_draft.hpp"
#include "dspark_matmul.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <immintrin.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#include <stdexcept>
#include <vector>

#include "nlohmann/json.hpp"
#include "tensor_utils/mapped_file.hpp"

namespace lfm3_dspark {
namespace {

constexpr int kHeads = 16, kKVHeads = 4, kHeadDim = 128, kKVWidth = kKVHeads * kHeadDim;
constexpr int kLayers = 4, kFFN = 6144, kWindow = 256, kDraftVocab = 32000, kMarkovRank = 256;
constexpr int kQ4Rows = 32, kQ4Cols = 256, kQ4Bytes = 4736;
constexpr int kBFPGroup = 8, kBFPBytes = 9, kExtendRows = 32, kMaxDraftThreads = 8;
using shape = std::vector<size_t>;

// Hybrid CPUs (e.g. Zen 5 + Zen 5c) stall on short OpenMP barriers when spawning >8 threads.
int draft_threads() {
#ifdef _OPENMP
    return std::max(1, std::min(omp_get_max_threads(), kMaxDraftThreads));
#else
    return 1;
#endif
}

float bf2f(uint16_t v) { return std::bit_cast<float>(static_cast<uint32_t>(v) << 16); }

float dot(const float* a, const float* b, int n) {
    __m512 sum = _mm512_setzero_ps();
    for (int i = 0; i < n; i += 16)
        sum = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), sum);
    return _mm512_reduce_add_ps(sum);
}

float dot_bf16(const uint16_t* a, const float* b, int n) {
    __m512 sum = _mm512_setzero_ps();
    for (int i = 0; i < n; i += 16) {
        const auto u = _mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i)));
        const auto x = _mm512_castsi512_ps(_mm512_slli_epi32(u, 16));
        sum = _mm512_fmadd_ps(x, _mm512_loadu_ps(b + i), sum);
    }
    return _mm512_reduce_add_ps(sum);
}

float dot_i8(const int8_t* a, const float* b) {
    __m512 lo = _mm512_setzero_ps(), hi = _mm512_setzero_ps();
    for (int i = 0; i < kMarkovRank; i += 32) {
        const auto w = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i));
        const auto w0 = _mm512_cvtepi8_epi32(_mm256_castsi256_si128(w));
        const auto w1 = _mm512_cvtepi8_epi32(_mm256_extracti128_si256(w, 1));
        lo = _mm512_fmadd_ps(_mm512_cvtepi32_ps(w0), _mm512_loadu_ps(b + i), lo);
        hi = _mm512_fmadd_ps(_mm512_cvtepi32_ps(w1), _mm512_loadu_ps(b + i + 16), hi);
    }
    return _mm512_reduce_add_ps(_mm512_add_ps(lo, hi));
}

struct choice {
    float score = -INFINITY;
    int id = 0;
};

choice better(choice a, choice b) {
    return b.score > a.score || (b.score == a.score && b.id < a.id) ? b : a;
}

void rms(float* out, const float* x, const uint16_t* weight, int n, float eps) {
    const float scale = 1.0f / std::sqrt(dot(x, x, n) / n + eps);
    for (int i = 0; i < n; ++i) out[i] = x[i] * scale * bf2f(weight[i]);
}

struct matrix {
    int rows, cols;
    const uint8_t* data;
    bool q4k;

    void unpack(int row, float* out) const {
        if (!q4k) {
            // BFP16EBS8 stores one exponent and 8 signed mantissas per group along K.
            const uint8_t* p = data + static_cast<size_t>(row) * (cols / kBFPGroup) * kBFPBytes;
            for (int j = 0; j < cols; j += kBFPGroup, p += kBFPBytes) {
                const float scale = p[0] < 6 ? 0.0f : std::ldexp(1.0f, p[0] - 133);
                for (int i = 0; i < kBFPGroup; ++i) out[j + i] = scale * static_cast<int8_t>(p[i + 1]);
            }
            return;
        }
        // FLM Q4_K stores 32x256 tiles with interleaved nibbles and negated BF16 mins.
        const int r = row % kQ4Rows;
        const uint8_t* p = data + static_cast<size_t>(row / kQ4Rows) * (cols / kQ4Cols) * kQ4Bytes;
        for (int j = 0; j < cols; j += kQ4Cols, p += kQ4Bytes) {
            uint16_t s, m;
            std::memcpy(&s, p + 4608 + 2 * r, sizeof(s));
            std::memcpy(&m, p + 4672 + 2 * r, sizeof(m));
            for (int group = 0; group < 8; ++group) {
                const float scale = bf2f(s) * p[group * kQ4Rows + r];
                const float min = bf2f(m) * p[256 + group * kQ4Rows + r];
                for (int c = group * 32; c < (group + 1) * 32; ++c) {
                    const int q = (p[512 + 16 * c + r / 2] >> (4 * (r % 2))) & 15;
                    out[j + c] = scale * q + min;
                }
            }
        }
    }
};

std::vector<float> linear(const matrix& w, const std::vector<float>& x, int rows) {
    std::vector<float> out(static_cast<size_t>(rows) * w.rows);
#pragma omp parallel num_threads(draft_threads())
    {
        std::vector<float> weight(w.cols);
#pragma omp for schedule(static)
        for (int n = 0; n < w.rows; ++n) {
            w.unpack(n, weight.data());
            for (int i = 0; i < rows; ++i)
                out[static_cast<size_t>(i) * w.rows + n] = dot(weight.data(), x.data() + static_cast<size_t>(i) * w.cols, w.cols);
        }
    }
    return out;
}

void project_into(dspark_matmul& backend, int id, const float* in, int rows, float* out) {
    backend.run(id, in, rows, out);
}

std::vector<float> project(dspark_matmul& backend, int id, const std::vector<float>& in, int rows, int width) {
    std::vector<float> out(static_cast<size_t>(rows) * width);
    backend.run(id, in.data(), rows, out.data());
    return out;
}

struct layer {
    matrix q, k, v, o, gate, up, down;
    const uint16_t *input_norm, *post_norm, *q_norm, *k_norm;
    bool sliding;
    int qkv_id = -1, out_id = -1, gate_up_id = -1, down_id = -1;
    std::vector<float> keys, values;
};

}  // namespace

struct drafter::Impl {
    mapped_file file;
    std::array<layer, kLayers> layers;
    matrix fc, lm_head;
    const uint16_t *hidden_norm, *final_norm, *markov_w1, *markov_w2, *confidence_w, *confidence_b;
    std::array<int, kDraftVocab> token_ids;
    std::vector<float> rope;
    float eps;
    int mask_token, length = 0;
    std::unique_ptr<dspark_matmul> backend;
    int fc_id = -1, kv_id = -1, head_id = -1;
    std::vector<int8_t> markov_i8;
    std::vector<float> markov_scale;
    // Reusable draft scratch buffers to avoid per-cycle heap allocation.
    mutable std::vector<float> s_x, s_h, s_qkv, s_q, s_k, s_v, s_attn, s_mix, s_gu, s_gate, s_down, s_logits;

    explicit Impl(const std::string& package_dir);
    void norm_rope(float* x, const uint16_t* norm, int heads, int pos) const;
    void attention(const layer& l, const float* q, const float* k, const float* v, float* out) const;
};

drafter::Impl::Impl(const std::string& package_dir) {
    const std::filesystem::path dir(package_dir);
    const auto path = dir / "dspark_weight.q4nx";
    std::error_code ec;
    const auto size = std::filesystem::file_size(path, ec);
    if (ec || size < sizeof(uint64_t) || !file.open(path.string(), 0, size))
        throw std::runtime_error("lfm3 DSpark: cannot map " + path.string());
    uint64_t header_size;
    std::memcpy(&header_size, file.data(), sizeof(header_size));
    if (header_size > size - sizeof(header_size)) throw std::runtime_error("lfm3 DSpark: invalid Q4NX header size");
    const uint8_t* header = file.data() + sizeof(header_size);
    const uint8_t* data = header + header_size;
    const size_t data_size = size - sizeof(header_size) - header_size;
    const auto tensors = nlohmann::json::parse(header, data);
    const auto& metadata = tensors.at("__metadata__");
    const auto format = metadata.at("matmul_format").get<std::string>();
    if (metadata.at("arch") != "lfm3_dspark" || (format != "q4k" && format != "bfp16"))
        throw std::runtime_error("lfm3 DSpark: invalid Q4NX format");
    const bool q4k = format == "q4k";

    auto tensor = [&](const std::string& name, const char* dtype, const shape& dims, size_t bytes) {
        const auto& t = tensors.at("model." + name);
        const auto offsets = t.at("data_offsets").get<std::array<size_t, 2>>();
        if (t.at("dtype") != dtype || t.at("shape").get<shape>() != dims || offsets[0] > offsets[1] ||
            offsets[1] > data_size || offsets[1] - offsets[0] != bytes)
            throw std::runtime_error("lfm3 DSpark: invalid tensor " + name);
        return data + offsets[0];
    };
    auto bf16 = [&](const std::string& name, const shape& dims, size_t elements) {
        const auto* p = tensor(name, "BF16", dims, elements * sizeof(uint16_t));
        if (reinterpret_cast<uintptr_t>(p) % alignof(uint16_t))
            throw std::runtime_error("lfm3 DSpark: unaligned tensor " + name);
        return reinterpret_cast<const uint16_t*>(p);
    };
    auto mat = [&](const std::string& name, size_t n, size_t k) {
        const auto* p = q4k ? tensor(name, "I8", {n / kQ4Rows, k / kQ4Cols, kQ4Bytes},
                                    (n / kQ4Rows) * (k / kQ4Cols) * kQ4Bytes)
                           : tensor(name, "U8", {n, k / kBFPGroup, kBFPBytes}, n * k / kBFPGroup * kBFPBytes);
        return matrix{static_cast<int>(n), static_cast<int>(k), p, q4k};
    };

    std::ifstream config_file(dir / "config.json");
    const auto config = nlohmann::json::parse(config_file);
    const auto& cfg = config.at("transformer_layer_config");
    const auto& types = cfg.at("layer_types");
    if (config.at("block_size") != kBlockSize || !config.at("sample_from_anchor").get<bool>() ||
        config.at("sliding_window_non_causal").get<bool>() || cfg.at("sliding_window") != kWindow ||
        types != nlohmann::json::array({"sliding_attention", "sliding_attention", "sliding_attention", "full_attention"}))
        throw std::runtime_error("lfm3 DSpark: unsupported block or attention layout");
    const auto taps = config.at("aux_hidden_state_layer_ids").get<std::vector<int>>();
    if (taps.size() != kTapLayers.size() ||
        !std::equal(taps.begin(), taps.end(), kTapLayers.begin(), [](int hf, int layer) { return hf == layer + 1; }))
        throw std::runtime_error("lfm3 DSpark: unsupported target tap layers");
    eps = cfg.at("rms_norm_eps");
    mask_token = config.at("mask_token_id");
    if (mask_token < 0 || mask_token >= kVocab || !(eps > 0) || !std::isfinite(eps))
        throw std::runtime_error("lfm3 DSpark: invalid mask token or RMSNorm epsilon");

    fc = mat("fc.weight", kHidden, kTapWidth);
    hidden_norm = bf16("hidden_norm.weight", {kHidden}, kHidden);
    final_norm = bf16("norm.weight", {kHidden}, kHidden);
    lm_head = mat("lm_head.weight", kDraftVocab, kHidden);
    markov_w1 = bf16("markov_head.markov_w1.weight", {kVocab, kMarkovRank}, static_cast<size_t>(kVocab) * kMarkovRank);
    markov_w2 = bf16("markov_head.markov_w2.weight", {kDraftVocab, kMarkovRank}, static_cast<size_t>(kDraftVocab) * kMarkovRank);
    confidence_w = bf16("confidence_head.proj.weight", {1, kHidden + kMarkovRank}, kHidden + kMarkovRank);
    confidence_b = bf16("confidence_head.proj.bias", {1}, 1);
    const auto* d2t = tensor("d2t", "I32", {kDraftVocab}, static_cast<size_t>(kDraftVocab) * sizeof(int32_t));
    for (int i = 0; i < kDraftVocab; ++i) {
        int32_t offset;
        std::memcpy(&offset, d2t + static_cast<size_t>(i) * sizeof(offset), sizeof(offset));
        const int64_t id = static_cast<int64_t>(i) + offset;
        if (id < 0 || id >= kVocab) throw std::runtime_error("lfm3 DSpark: invalid d2t offset");
        token_ids[i] = static_cast<int>(id);
    }

    for (int i = 0; i < kLayers; ++i) {
        auto& l = layers[i];
        const std::string prefix = "layers." + std::to_string(i) + ".";
        const auto a = prefix + "self_attn.";
        l.q = mat(a + "q_proj.weight", kHidden, kHidden);
        l.k = mat(a + "k_proj.weight", kKVWidth, kHidden);
        l.v = mat(a + "v_proj.weight", kKVWidth, kHidden);
        l.o = mat(a + "o_proj.weight", kHidden, kHidden);
        l.gate = mat(prefix + "mlp.gate_proj.weight", kFFN, kHidden);
        l.up = mat(prefix + "mlp.up_proj.weight", kFFN, kHidden);
        l.down = mat(prefix + "mlp.down_proj.weight", kHidden, kFFN);
        l.input_norm = bf16(prefix + "input_layernorm.weight", {kHidden}, kHidden);
        l.post_norm = bf16(prefix + "post_attention_layernorm.weight", {kHidden}, kHidden);
        l.q_norm = bf16(a + "q_norm.weight", {kHeadDim}, kHeadDim);
        l.k_norm = bf16(a + "k_norm.weight", {kHeadDim}, kHeadDim);
        l.sliding = i < kLayers - 1;
        if (l.sliding) {
            l.keys.resize(static_cast<size_t>(kWindow) * kKVWidth);
            l.values.resize(static_cast<size_t>(kWindow) * kKVWidth);
        }
    }

    rope.resize(static_cast<size_t>(kMaxContext + kBlockSize) * kHeadDim);
    const float theta = cfg.at("rope_parameters").at("rope_theta");
    if (!(theta > 0) || !std::isfinite(theta)) throw std::runtime_error("lfm3 DSpark: invalid RoPE theta");
    for (int i = 0; i < kHeadDim / 2; ++i) {
        const float freq = std::pow(theta, -2.0f * i / kHeadDim);
        for (int pos = 0; pos < kMaxContext + kBlockSize; ++pos) {
            const size_t base = static_cast<size_t>(pos) * kHeadDim;
            rope[base + i] = std::cos(pos * freq);
            rope[base + kHeadDim / 2 + i] = std::sin(pos * freq);
        }
    }
}

void drafter::Impl::norm_rope(float* x, const uint16_t* norm, int heads, int pos) const {
    const float* cs = rope.data() + static_cast<size_t>(pos) * kHeadDim;
    for (int h = 0; h < heads; ++h, x += kHeadDim) {
        rms(x, x, norm, kHeadDim, eps);
        for (int i = 0; i < kHeadDim / 2; ++i) {
            const float a = x[i], b = x[i + kHeadDim / 2];
            const float c = cs[i], s = cs[i + kHeadDim / 2];
            x[i] = a * c - b * s;
            x[i + kHeadDim / 2] = b * c + a * s;
        }
    }
}

void drafter::Impl::attention(const layer& l, const float* q, const float* k, const float* v, float* out) const {
    constexpr float scale = 0.08838834764831845f; // 1 / sqrt(128)
    std::fill_n(out, static_cast<size_t>(kBlockSize) * kHidden, 0.0f);
#pragma omp parallel for schedule(static) num_threads(draft_threads())
    for (int i = 0; i < kBlockSize * kHeads; ++i) {
        const int row = i / kHeads, anchor = length;
        const int head_offset = (i % kHeads) / (kHeads / kKVHeads) * kHeadDim;
        // SWA attends to a causal window. The full-attention layer sees the entire draft block.
        const int first = l.sliding ? std::max(0, anchor + row - kWindow + 1) : 0;
        const int last = anchor + (l.sliding ? row + 1 : kBlockSize);
        const auto key = [&](int p) {
            return (p < anchor ? l.keys.data() + static_cast<size_t>(l.sliding ? p % kWindow : p) * kKVWidth
                               : k + static_cast<size_t>(p - anchor) * kKVWidth) + head_offset;
        };
        const auto value = [&](int p) {
            return (p < anchor ? l.values.data() + static_cast<size_t>(l.sliding ? p % kWindow : p) * kKVWidth
                               : v + static_cast<size_t>(p - anchor) * kKVWidth) + head_offset;
        };
        const int span = last - first;
        std::array<float, kWindow + kBlockSize> stack_scores;
        std::vector<float> heap_scores;
        float* scores = span <= static_cast<int>(stack_scores.size())
            ? stack_scores.data()
            : (heap_scores.resize(static_cast<size_t>(span)), heap_scores.data());
        float max_score = -INFINITY;
        for (int p = first; p < last; ++p) {
            const float s = scale * dot(q + static_cast<size_t>(i) * kHeadDim, key(p), kHeadDim);
            scores[p - first] = s;
            if (s > max_score) max_score = s;
        }
        float sum = 0;
        for (int idx = 0; idx < span; ++idx) {
            scores[idx] = std::exp(scores[idx] - max_score);
            sum += scores[idx];
        }
        const float inv_sum = 1.0f / sum;
        float* dst = out + static_cast<size_t>(i) * kHeadDim;
        for (int p = first; p < last; ++p) {
            const float prob = scores[p - first] * inv_sum;
            const float* src = value(p);
            for (int j = 0; j < kHeadDim; ++j) dst[j] += prob * src[j];
        }
    }
}

drafter::drafter(const std::string& package_dir) : impl_(std::make_unique<Impl>(package_dir)) {}
drafter::~drafter() = default;

void drafter::load_npu(npu_xclbin_manager& manager, const std::string& xclbin) {
    auto& s = *impl_;
    auto backend = std::make_unique<dspark_matmul>(manager, xclbin);
    auto add = [&](std::initializer_list<const matrix*> weights) {
        std::vector<dspark_matmul::part> parts;
        for (const auto* w : weights) parts.push_back({w->data, w->rows});
        return backend->add(parts, (*weights.begin())->cols, s.fc.q4k);
    };
    s.fc_id = add({&s.fc});
    s.kv_id = add({&s.layers[0].k, &s.layers[0].v, &s.layers[1].k, &s.layers[1].v,
                   &s.layers[2].k, &s.layers[2].v, &s.layers[3].k, &s.layers[3].v});
    for (auto& l : s.layers) {
        l.qkv_id = add({&l.q, &l.k, &l.v});
        l.out_id = add({&l.o});
        l.gate_up_id = add({&l.gate, &l.up});
        l.down_id = add({&l.down});
    }
    s.head_id = add({&s.lm_head});
    backend->upload();

    // One symmetric scale per output row keeps the dense Markov projection in the host L3 cache.
    s.markov_i8.resize(static_cast<size_t>(kDraftVocab) * kMarkovRank);
    s.markov_scale.resize(kDraftVocab);
#pragma omp parallel for schedule(static) num_threads(draft_threads())
    for (int j = 0; j < kDraftVocab; ++j) {
        const size_t offset = static_cast<size_t>(j) * kMarkovRank;
        const auto* src = s.markov_w2 + offset;
        float magnitude = 0.0f;
        for (int i = 0; i < kMarkovRank; ++i) magnitude = std::max(magnitude, std::abs(bf2f(src[i])));
        s.markov_scale[j] = magnitude / 127.0f;
        const float inv = magnitude > 0.0f ? 127.0f / magnitude : 0.0f;
        for (int i = 0; i < kMarkovRank; ++i)
            s.markov_i8[offset + i] = static_cast<int8_t>(std::nearbyint(bf2f(src[i]) * inv));
    }
    s.backend = std::move(backend);
}
void drafter::reset() { impl_->length = 0; }
int drafter::context_length() const { return impl_->length; }

void drafter::extend(const uint16_t* taps, int rows) {
    auto& s = *impl_;
    for (int begin = 0; begin < rows; begin += kExtendRows) {
        const int n = std::min(kExtendRows, rows - begin);
        const uint16_t* src = taps + static_cast<size_t>(begin) * kTapWidth;
        std::vector<float> x(static_cast<size_t>(n) * kTapWidth);
        std::transform(src, src + x.size(), x.begin(), bf2f);
        // Long prefill chunks reuse each CPU weight row across all their input rows.
        auto* backend = n <= kBlockSize ? s.backend.get() : nullptr;
        auto h = backend ? project(*backend, s.fc_id, x, n, kHidden) : linear(s.fc, x, n);
        for (int i = 0; i < n; ++i) {
            float* row = h.data() + static_cast<size_t>(i) * kHidden;
            rms(row, row, s.hidden_norm, kHidden, s.eps);
        }
        constexpr int kv_stride = kLayers * 2 * kKVWidth;
        auto kv = backend ? project(*backend, s.kv_id, h, n, kv_stride) : std::vector<float>{};
        for (int li = 0; li < kLayers; ++li) {
            auto& l = s.layers[li];
            const auto v = backend ? std::vector<float>{} : linear(l.v, h, n);
            auto k = backend ? std::vector<float>{} : linear(l.k, h, n);
            if (!l.sliding) {
                l.keys.resize(static_cast<size_t>(s.length + n) * kKVWidth);
                l.values.resize(static_cast<size_t>(s.length + n) * kKVWidth);
            }
            for (int i = 0; i < n; ++i) {
                const int pos = s.length + i, slot = l.sliding ? pos % kWindow : pos;
                float* krow = backend ? kv.data() + static_cast<size_t>(i) * kv_stride + static_cast<size_t>(li) * 2 * kKVWidth
                                      : k.data() + static_cast<size_t>(i) * kKVWidth;
                const float* vrow = backend ? krow + kKVWidth : v.data() + static_cast<size_t>(i) * kKVWidth;
                s.norm_rope(krow, l.k_norm, kKVHeads, pos);
                std::copy_n(krow, kKVWidth, l.keys.data() + static_cast<size_t>(slot) * kKVWidth);
                std::copy_n(vrow, kKVWidth, l.values.data() + static_cast<size_t>(slot) * kKVWidth);
            }
        }
        s.length += n;
    }
}

int drafter::draft(int anchor, const uint16_t* embeddings, int count, float min_confidence, int* out) const {
    const auto& s = *impl_;
    constexpr size_t kBlockHidden = static_cast<size_t>(kBlockSize) * kHidden;
    constexpr size_t kBlockKV = static_cast<size_t>(kBlockSize) * kKVWidth;
    constexpr size_t kBlockFFN = static_cast<size_t>(kBlockSize) * kFFN;
    constexpr int kQKVStride = kHidden + 2 * kKVWidth;
    if (s.s_x.empty()) {
        s.s_x.resize(kBlockHidden);
        s.s_h.resize(kBlockHidden);
        s.s_qkv.resize(static_cast<size_t>(kBlockSize) * kQKVStride);
        s.s_q.resize(kBlockHidden);
        s.s_k.resize(kBlockKV);
        s.s_v.resize(kBlockKV);
        s.s_attn.resize(kBlockHidden);
        s.s_mix.resize(kBlockHidden);
        s.s_gu.resize(kBlockFFN * 2);
        s.s_gate.resize(kBlockFFN);
        s.s_down.resize(kBlockHidden);
        s.s_logits.resize(static_cast<size_t>(kMaxDraft) * kDraftVocab);
    }
    auto& x = s.s_x;
    auto& h = s.s_h;
    for (int i = 0; i < kBlockSize; ++i) {
        const uint16_t* emb = embeddings + static_cast<size_t>(i == 0 ? anchor : s.mask_token) * kHidden;
        std::transform(emb, emb + kHidden, x.data() + static_cast<size_t>(i) * kHidden, bf2f);
    }
    for (const auto& l : s.layers) {
        for (int i = 0; i < kBlockSize; ++i)
            rms(h.data() + static_cast<size_t>(i) * kHidden, x.data() + static_cast<size_t>(i) * kHidden, l.input_norm,
                kHidden, s.eps);
        if (s.backend) {
            project_into(*s.backend, l.qkv_id, h.data(), kBlockSize, s.s_qkv.data());
            for (int i = 0; i < kBlockSize; ++i) {
                const auto* row = s.s_qkv.data() + static_cast<size_t>(i) * kQKVStride;
                std::copy_n(row, kHidden, s.s_q.data() + static_cast<size_t>(i) * kHidden);
                std::copy_n(row + kHidden, kKVWidth, s.s_k.data() + static_cast<size_t>(i) * kKVWidth);
                std::copy_n(row + kHidden + kKVWidth, kKVWidth, s.s_v.data() + static_cast<size_t>(i) * kKVWidth);
            }
        } else {
            s.s_q = linear(l.q, h, kBlockSize);
            s.s_k = linear(l.k, h, kBlockSize);
            s.s_v = linear(l.v, h, kBlockSize);
        }
        for (int i = 0; i < kBlockSize; ++i) {
            s.norm_rope(s.s_q.data() + static_cast<size_t>(i) * kHidden, l.q_norm, kHeads, s.length + i);
            s.norm_rope(s.s_k.data() + static_cast<size_t>(i) * kKVWidth, l.k_norm, kKVHeads, s.length + i);
        }
        s.attention(l, s.s_q.data(), s.s_k.data(), s.s_v.data(), s.s_attn.data());
        if (s.backend) project_into(*s.backend, l.out_id, s.s_attn.data(), kBlockSize, s.s_mix.data());
        else s.s_mix = linear(l.o, s.s_attn, kBlockSize);
        for (size_t i = 0; i < kBlockHidden; ++i) x[i] += s.s_mix[i];
        for (int i = 0; i < kBlockSize; ++i)
            rms(h.data() + static_cast<size_t>(i) * kHidden, x.data() + static_cast<size_t>(i) * kHidden, l.post_norm,
                kHidden, s.eps);
        if (s.backend) {
            project_into(*s.backend, l.gate_up_id, h.data(), kBlockSize, s.s_gu.data());
            for (int i = 0; i < kBlockSize; ++i) {
                const auto* g = s.s_gu.data() + static_cast<size_t>(i) * 2 * kFFN;
                float* dst = s.s_gate.data() + static_cast<size_t>(i) * kFFN;
                for (int j = 0; j < kFFN; ++j) dst[j] = g[j] / (1.0f + std::exp(-g[j])) * g[kFFN + j];
            }
            project_into(*s.backend, l.down_id, s.s_gate.data(), kBlockSize, s.s_down.data());
        } else {
            s.s_gate = linear(l.gate, h, kBlockSize);
            const auto up = linear(l.up, h, kBlockSize);
            for (size_t i = 0; i < kBlockFFN; ++i) s.s_gate[i] = s.s_gate[i] / (1.0f + std::exp(-s.s_gate[i])) * up[i];
            s.s_down = linear(l.down, s.s_gate, kBlockSize);
        }
        for (size_t i = 0; i < kBlockHidden; ++i) x[i] += s.s_down[i];
    }
    for (int i = 0; i < count; ++i)
        rms(h.data() + static_cast<size_t>(i) * kHidden, x.data() + static_cast<size_t>(i) * kHidden, s.final_norm,
            kHidden, s.eps);
    std::array<float, kMarkovRank> markov;
    const auto embed_markov = [&](int token) {
        const auto* p = s.markov_w1 + static_cast<size_t>(token) * kMarkovRank;
        std::transform(p, p + kMarkovRank, markov.begin(), bf2f);
    };
    const auto confident = [&](int row) {
        if (min_confidence <= 0.0f) return true;
        const float score = dot_bf16(s.confidence_w, h.data() + static_cast<size_t>(row) * kHidden, kHidden) +
            dot_bf16(s.confidence_w + kHidden, markov.data(), kMarkovRank) + bf2f(*s.confidence_b);
        return 1.0f / (1.0f + std::exp(-score)) >= min_confidence;
    };
    embed_markov(anchor);
    if (!confident(0)) return 0;
    if (s.backend) project_into(*s.backend, s.head_id, h.data(), count, s.s_logits.data());
    else s.s_logits = linear(s.lm_head, h, count);
    const int nthreads = draft_threads();
    for (int i = 0; i < count; ++i) {
        if (i > 0) {
            embed_markov(out[i - 1]);
            if (!confident(i)) return i;
        }
        const float* row = s.s_logits.data() + static_cast<size_t>(i) * kDraftVocab;
        std::array<choice, kMaxDraftThreads> partial{};
#pragma omp parallel num_threads(nthreads)
        {
#ifdef _OPENMP
            const int tid = omp_get_thread_num();
#else
            const int tid = 0;
#endif
            choice local;
#pragma omp for schedule(static) nowait
            for (int j = 0; j < kDraftVocab; ++j) {
                const size_t offset = static_cast<size_t>(j) * kMarkovRank;
                const float bias = s.backend ? s.markov_scale[j] * dot_i8(s.markov_i8.data() + offset, markov.data())
                                             : dot_bf16(s.markov_w2 + offset, markov.data(), kMarkovRank);
                local = better(local, {row[j] + bias, j});
            }
            partial[tid] = local;
        }
        choice best;
        for (int t = 0; t < nthreads; ++t) best = better(best, partial[t]);
        out[i] = s.token_ids[best.id];
    }
    return count;
}

}  // namespace lfm3_dspark
