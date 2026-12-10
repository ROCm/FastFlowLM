// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file d1_npu.hpp
/// \brief d1_npu: the LiquidAI d1 (LFM3 backbone, set attention) prompt encoder on the NPU
/// \note  One pass over packed independent sequences [state][question 1]..[question N]: the conv and sliding-window
///        layers are causal per sequence, the full-attention layers use the d1 set mask (every token sees the
///        state, the state sees every token, a question token its own question). Returns final-norm hidden rows
///        for the application-side readout.
#pragma once
#include <memory>
#include <vector>
#include "lm_config.hpp"
#include "npu_utils/npu_utils.hpp"
#include "tensor_utils/q4_npu_eXpress.hpp"
#include "decision_model.hpp"

/// One sequence of a d1 pass
struct d1_sequence {
    std::vector<int> ids;              ///< tokens (media placeholders included), 1..max_length()
    /// question edges: question g (1-based) owns tokens [edges[g - 1], edges[g]); edges[0] = the state length,
    /// edges.back() <= ids.size(); at most 16 questions. Empty: one question over the whole sequence (bidirectional).
    std::vector<int> edges;
    /// input embedding rows that replace the token embedding (media): rows [embed_pos, embed_pos + embed_rows) of
    /// the sequence, bf16 [embed_rows][hidden_size()]; not copied, must outlive the call
    int embed_pos = 0;
    int embed_rows = 0;
    const bf16* embeds = nullptr;
    /// rows to return (positions in the sequence); empty: the last token only
    std::vector<int> rows;
};

class d1_npu : public decision_model {
public:
    /// \param config the package's config.json
    /// \param npu_instance the xclbin manager (mm.xclbin and attn.xclbin of the model's folder)
    /// \param max_length longest sequence accepted, in tokens
    d1_npu(LM_Config config, npu_xclbin_manager* npu_instance, int max_length = 32768);
    ~d1_npu();
    d1_npu(const d1_npu&) = delete;
    d1_npu& operator=(const d1_npu&) = delete;

    void load_weights(Q4NX& q4nx) override;

    /// one pass over every sequence; per sequence its requested rows (final-norm hidden, bf16 [hidden_size()])
    std::vector<std::vector<buffer<bf16>>> encode_rows(const std::vector<d1_sequence>& seqs);

    /// every prompt as one bidirectional question (no state); its last token's row
    std::vector<buffer<bf16>> encode_batch(const std::vector<std::vector<int>>& ids, void* payload = nullptr) override;
    buffer<bf16> encode(const std::vector<int>& ids, void* payload = nullptr) override;
    int max_length() override;
    int hidden_size() override;

    /// the token embedding row of `id` (bf16 [hidden_size()]), for callers that build media rows
    const bf16* embedding_row(int id) const;

    struct Impl;
private:
    Impl* _impl;
};
