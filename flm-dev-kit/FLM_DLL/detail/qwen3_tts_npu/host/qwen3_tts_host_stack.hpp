// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file qwen3_tts_host_stack.hpp
/// \brief Qwen3 decoder layers on the host (fp32 math on bf16 weights): QK-norm, grouped-query attention with RoPE,
///        SiLU MLP, final RMSNorm, and a KV cache. The talker (28 x 2048) and the code predictor (5 x 1024) use it.
#pragma once
#include <string>
#include <vector>

#include "qwen3_tts_host_math.hpp"

namespace qwen3_tts::host {

struct stack_config {
    int layers = 0, hidden = 0, heads = 0, kv_heads = 0, head_dim = 0, intermediate = 0;
    float eps = 1e-6f;
    double rope_theta = 1e6;
};

struct layer_weights {
    bf16_matrix q, k, v, o, gate, up, down;
    std::vector<float> input_norm, post_norm, q_norm, k_norm;
};

class decoder_stack {
public:
    decoder_stack(const stack_config& config, std::vector<layer_weights> layers, std::vector<float> final_norm);

    void reset() { length_ = 0; }
    int position() const { return length_; }
    const stack_config& config() const { return c_; }
    void set_threads(int n) { threads_ = n > 0 ? n : 1; }
    int threads() const { return threads_; }

    /// count rows (count x hidden) at the next positions, each seeing the cache and the rows before it;
    /// out = the final-normed hidden rows (count x hidden)
    void forward(const float* x, int count, float* out);

private:
    void attention(int layer, int count);
    void reserve(int length);

    stack_config c_;
    std::vector<layer_weights> w_;
    std::vector<float> final_norm_;
    int threads_ = 1;
    int length_ = 0, capacity_ = 0;
    std::vector<std::vector<float>> keys_, values_;   ///< per layer [capacity][kv_heads * head_dim], keys after RoPE
    std::vector<float> residual_, normed_, q_, k_, v_, attn_, gate_, up_, act_, cos_, sin_, scores_;
};

}  // namespace qwen3_tts::host
