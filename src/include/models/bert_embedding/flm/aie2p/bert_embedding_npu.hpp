// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file bert_embedding_npu.hpp
/// \brief bert_embedding_npu: fused single-dispatch int8 BERT encoder on AIE2P
///        (width 384 on 32 cores: 256t direct / 512t slotted; width 768 on 16+16 cores: 128t direct / 512t slotted).
#pragma once

#include <functional>
#include <string>
#include <vector>
#include "lm_config.hpp"
#include "npu_utils/npu_utils.hpp"
#include "tensor_utils/q4_npu_eXpress.hpp"
#include "embedding_model.hpp"

/// Maximum input length (including [CLS]/[SEP]) supported by this engine build.
extern "C" int flm_bert_embedding_max_input_tokens() noexcept;

class bert_embedding_npu : public embedding_model {
public:
    bert_embedding_npu(LM_Config config, npu_xclbin_manager* npu_instance);
    ~bert_embedding_npu();
    bert_embedding_npu(const bert_embedding_npu&) = delete;
    bert_embedding_npu& operator=(const bert_embedding_npu&) = delete;

    void load_weights(Q4NX& q4nx) override;

    /// \brief L2-normalised embedding [hidden_size] of a single token sequence (special tokens included)
    buffer<bf16> embed(std::vector<int>& tokens) override;

    /// \brief L2-normalised embedding [hidden_size] in fp32
    std::vector<float> embed_f32(const std::vector<int>& ids);

    /// \brief L2-normalised embeddings [batch][hidden_size] in fp32, packing multiple texts per NPU dispatch
    std::vector<std::vector<float>> embed_batch_f32(
        const std::vector<std::vector<int>>& batch,
        const std::function<bool()>& cancelled = {});

    int max_input_tokens() const;
    int embedding_dim() const;

    struct Impl;
private:
    Impl* _impl;
};
