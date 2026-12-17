// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#include "qwen3_tts_host_stack.hpp"

#include <omp.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

namespace qwen3_tts::host {

decoder_stack::decoder_stack(const stack_config& config, std::vector<layer_weights> layers, std::vector<float> final_norm)
    : c_(config), w_(std::move(layers)), final_norm_(std::move(final_norm)), keys_((size_t)config.layers),
      values_((size_t)config.layers) {}

void decoder_stack::reserve(int length) {
    if (length <= capacity_) return;
    const int capacity = std::max(length, std::max(256, capacity_ * 2));
    const size_t width = (size_t)c_.kv_heads * c_.head_dim;
    for (int l = 0; l < c_.layers; ++l) {
        keys_[(size_t)l].resize((size_t)capacity * width);
        values_[(size_t)l].resize((size_t)capacity * width);
    }
    capacity_ = capacity;
}

void decoder_stack::forward(const float* x, int count, float* out) {
    const int D = c_.hidden, HD = c_.head_dim;
    const size_t rows = (size_t)count;
    reserve(length_ + count);
    residual_.assign(x, x + rows * D);
    normed_.resize(rows * D);
    q_.resize(rows * c_.heads * HD);
    k_.resize(rows * c_.kv_heads * HD);
    v_.resize(rows * c_.kv_heads * HD);
    attn_.resize(rows * std::max(c_.heads * HD, D));
    gate_.resize(rows * c_.intermediate);
    up_.resize(rows * c_.intermediate);
    act_.resize(rows * c_.intermediate);
    cos_.resize(rows * HD);
    sin_.resize(rows * HD);
    for (int i = 0; i < count; ++i)
        rope_table(length_ + i, HD, c_.rope_theta, cos_.data() + (size_t)i * HD, sin_.data() + (size_t)i * HD);

    for (int l = 0; l < c_.layers; ++l) {
        const layer_weights& w = w_[(size_t)l];
        for (int i = 0; i < count; ++i)
            rms_norm(residual_.data() + (size_t)i * D, w.input_norm.data(), D, c_.eps, normed_.data() + (size_t)i * D);
        matmul(normed_.data(), count, w.q, q_.data(), threads_);
        matmul(normed_.data(), count, w.k, k_.data(), threads_);
        matmul(normed_.data(), count, w.v, v_.data(), threads_);
        attention(l, count);
        matmul(attn_.data(), count, w.o, normed_.data(), threads_);
        for (size_t e = 0; e < rows * D; ++e) residual_[e] += normed_[e];

        for (int i = 0; i < count; ++i)
            rms_norm(residual_.data() + (size_t)i * D, w.post_norm.data(), D, c_.eps, normed_.data() + (size_t)i * D);
        matmul(normed_.data(), count, w.gate, gate_.data(), threads_);
        matmul(normed_.data(), count, w.up, up_.data(), threads_);
        silu_mul(gate_.data(), up_.data(), (int)(rows * c_.intermediate), act_.data());
        matmul(act_.data(), count, w.down, normed_.data(), threads_);
        for (size_t e = 0; e < rows * D; ++e) residual_[e] += normed_[e];
    }
    for (int i = 0; i < count; ++i)
        rms_norm(residual_.data() + (size_t)i * D, final_norm_.data(), D, c_.eps, out + (size_t)i * D);
    length_ += count;
}

void decoder_stack::attention(int layer, int count) {
    const int HD = c_.head_dim, H = c_.heads, KVH = c_.kv_heads, group = H / KVH;
    const size_t width = (size_t)KVH * HD;
    const layer_weights& w = w_[(size_t)layer];
    float* keys = keys_[(size_t)layer].data();
    float* values = values_[(size_t)layer].data();

    for (int i = 0; i < count; ++i) {
        const float* cos = cos_.data() + (size_t)i * HD;
        const float* sin = sin_.data() + (size_t)i * HD;
        for (int h = 0; h < H; ++h) {
            float* q = q_.data() + ((size_t)i * H + h) * HD;
            rms_norm(q, w.q_norm.data(), HD, c_.eps, q);
            rope(q, HD, cos, sin);
        }
        float* key_row = keys + (size_t)(length_ + i) * width;
        float* value_row = values + (size_t)(length_ + i) * width;
        for (int h = 0; h < KVH; ++h) {
            float* k = key_row + (size_t)h * HD;
            rms_norm(k_.data() + ((size_t)i * KVH + h) * HD, w.k_norm.data(), HD, c_.eps, k);
            rope(k, HD, cos, sin);
        }
        std::memcpy(value_row, v_.data() + (size_t)i * width, width * sizeof(float));
    }

    const int total = length_ + count;
    scores_.resize((size_t)threads_ * total);
    const float scale = 1.0f / std::sqrt((float)HD);
    const int tasks = count * H;
#pragma omp parallel for num_threads(threads_) schedule(static)
    for (int task = 0; task < tasks; ++task) {
        const int i = task / H, h = task % H, kv = h / group;
        const int visible = length_ + i + 1;
        float* scores = scores_.data() + (size_t)omp_get_thread_num() * total;
        const float* q = q_.data() + ((size_t)i * H + h) * HD;
        float top = -std::numeric_limits<float>::infinity();
        for (int j = 0; j < visible; ++j) {
            scores[j] = dot(q, keys + (size_t)j * width + (size_t)kv * HD, HD) * scale;
            top = std::max(top, scores[j]);
        }
        float sum = 0;
        for (int j = 0; j < visible; ++j) {
            scores[j] = std::exp(scores[j] - top);
            sum += scores[j];
        }
        float* out = attn_.data() + ((size_t)i * H + h) * HD;
        std::fill(out, out + HD, 0.0f);
        for (int j = 0; j < visible; ++j) {
            const float p = scores[j] / sum;
            const float* v = values + (size_t)j * width + (size_t)kv * HD;
            for (int d = 0; d < HD; ++d) out[d] += p * v[d];
        }
    }
}

}  // namespace qwen3_tts::host
