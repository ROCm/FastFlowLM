// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file gemma4_moe_prefill.hpp
/// \brief Batched prefill of Gemma 4 MoE: a chunk of prompt tokens through all layers
///        at once, writing the decode KV cache as it goes
/// \note Per layer (h = the residual stream, bf16):
///         xn = input_norm(h) -> dequant_mm(q|k|v) -> q/k norm + RoPE, v_norm
///           -> attention (sliding window or global) -> dequant_mm(o)
///         h1 = h + post_attn_norm(o)
///         dense = post_ff_norm_1(down(gelu_tanh(gate) * up)(pre_ff_norm(h1)))
///         moe   = post_ff_norm_2(sum over the top 8 experts of weight * expert(pre_ff_norm_2(h1)))
///         h = (h1 + post_ff_norm(dense + moe)) * layer_scalar
///       The K/V rows go into the decode cache after the layer's attention (a sliding
///       layer keeps a ring; see gemma4_moe_cpu::kv_source).
#pragma once
#include <memory>
#include <string>
#include <vector>
#include "gemma4_moe_npu_def.hpp"
#include "gemma4_moe_prefill_ops.hpp"
#include "gemma4_moe_cpu_functions.hpp"

/// \brief the decode buffers of one layer, which the prefill reads (weights) and
///        writes (KV cache) in place
struct gemma4_moe_layer_buffers {
    buffer<u8>* proj;
    buffer<bf16>* rms;
    buffer<bf16>* rope_rms;
    buffer<bf16>* kv_cache;
    float layer_scalar;
    const std::vector<float>* expert_scale;
};

class gemma4_moe_prefill_context {
public:
    explicit gemma4_moe_prefill_context(gemma4_moe_desc& desc) : desc(desc) {}

    /// \brief L tokens at positions pos0 .. pos0 + L - 1 through every layer
    /// \param x in: the embeddings [L][D]; out: the last layer's output [L][D]
    /// \param layers the decode buffers, one entry per layer
    /// \param MAX_L the KV cache length the caches were allocated with
    /// \param blk nullptr, or the image block of each row (-1: text), see gemma4_moe_cpu::attention
    void forward(bf16* x, int L, int pos0, std::vector<gemma4_moe_layer_buffers>& layers, uint32_t MAX_L,
                 const int* blk = nullptr);

    // ---- where each weight is in a layer's proj buffer (gemma4_moe_desc::load_layer_weights) ----
    gemma4_moe_cpu::q4k_matrix qkv(int layer, const buffer<u8>& proj) const;      // [q | k (| v)]
    gemma4_moe_cpu::q4k_matrix o(int layer, const buffer<u8>& proj) const;        // D_PAD rows
    gemma4_moe_cpu::q4k_matrix up_gate(int layer, const buffer<u8>& proj) const;  // [up 256 | gate 256] per round
    gemma4_moe_cpu::q4k_matrix down(int layer, const buffer<u8>& proj) const;     // D_PAD rows
    gemma4_moe_cpu::q4k_matrix expert_up_gate(int layer, int expert, const buffer<u8>& proj) const;
    gemma4_moe_cpu::q4k_matrix expert_down(int layer, int expert, const buffer<u8>& proj) const;

private:
    gemma4_moe_desc& desc;

    void _mm(bf16* y, const gemma4_moe_cpu::q4k_matrix& w, const bf16* x, int L);

    // scratch, grown to the largest chunk seen
    int capacity = 0;
    std::vector<bf16> xn, qkv_out, k_new, v_new, attn_out, proj_out, fused, hid;
    std::vector<float> dense_n, logits, moe_sum;
    void _reserve(int L);

    void _attention_block(int layer, bf16* x, int L, int pos0, gemma4_moe_layer_buffers& buf, uint32_t MAX_L, const int* blk);
    void _ffn(int layer, bf16* x, int L, gemma4_moe_layer_buffers& buf);

    // GEMMA4_MOE_TIME_PREFILL=1: time per stage, summed over a forward() and printed at its end
    enum stage_t { S_NORM, S_MM_ATTN, S_ROPE_KV, S_ATTN, S_MM_DENSE, S_ROUTER, S_MM_EXPERT, S_GLU_ADD, S_COUNT };
    double stage_us[S_COUNT] = {};
};
