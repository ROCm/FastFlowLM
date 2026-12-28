// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file exaone_npu_sequence.hpp
/// \brief NPU instruction sequences of the EXAONE 3.5 decode overlay (FLM_Xclbin/EXAONE3_5/decoding).
#pragma once
#include "npu_utils/npu_instr_utils.hpp"

struct exaone_desc;

class exaone_npu_sequence {
public:
    /// \param desc the weight layout, owned by the engine; its offsets are read when moving weights
    /// \param MAX_L rows of the KV cache buffers
    exaone_npu_sequence(const exaone_desc& desc, uint32_t MAX_L);
    ~exaone_npu_sequence();

    /// \brief the runtime parameters of one token (the same for every layer), L rows of context including it
    void gen_layer_rtp_seq(npu_sequence* seq, uint32_t L);
    /// \brief one decoder layer: args (x, proj weights, rms weights, rope table, kv cache)
    void gen_layer_seq(npu_sequence* seq, uint32_t L);
    /// \brief final norm and lm_head: args (logits, lm_head weights, x, final norm weight)
    void gen_lm_head_seq(npu_sequence* seq);
    void set_max_length(uint32_t MAX_L);

    /// \brief element offsets of the four KV planes (K heads 0-3, K 4-7, V 0-3, V 4-7) in a layer's cache
    size_t get_k03_offset() const;
    size_t get_k47_offset() const;
    size_t get_v03_offset() const;
    size_t get_v47_offset() const;

private:
    struct Impl;
    Impl* _impl;
};
