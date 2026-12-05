// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file qwen4_moe_mtp.hpp
/// \brief Native MTP (`blk.40`) speculative decoding engine for Qwen4-35B-A3B (`q4m`).
///
/// Features:
///   - Loads sibling `mtp.q4nx` (zero pinned NPU BOs, zero extra xclbins!)
///   - Multilingual top-64K Q4_K draft LM head (~2.5 ms/draft, 0% vocabulary loss via full 248K verify)
///   - Confidence-based adaptive `draft_k` (1..3 drafts/cycle)
///   - Exact Leviathan et al. (2023) speculative rejection sampling for `temperature > 0` (`top_k`/`top_p`/`min_p`)
///   - Verifies batches of K tokens on official `q4m::model::forward` (`prefill_overlay.xclbin`) + `model::lm_head`
///     with O(1) recurrent-state rollback (`model::rewind_speculate`)
#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "qwen4_moe_host.hpp"

namespace q4m {

struct mtp_sampling_params {
    float temperature = 0.0f;
    int top_k = 0;
    float top_p = 1.0f;
    float min_p = 0.0f;
    uint64_t seed = 0;
};

using mtp_chooser_t = std::function<int(int row_idx, const float* row_logits, int vocab_size)>;

class mtp_engine {
public:
    mtp_engine();
    ~mtp_engine();
    mtp_engine(const mtp_engine&) = delete;
    mtp_engine& operator=(const mtp_engine&) = delete;

    /// \brief Try loading sibling `mtp.q4nx` from `model_dir`. Returns false cleanly if absent.
    bool load(const std::string& model_dir, int max_len);
    bool is_loaded() const;

    /// \brief Reset KV cache & pending history (called on clear_context / reset / restore).
    void reset();
    void reset_stats();

    /// \brief Record trunk pre-head hyper-states `[T][HCD]` for tokens `ids[0..T-1]` so MTP stays aligned.
    void record_trunk(const int* ids, const float* res_hc, int T);

    /// \brief Configure stop tokens, optional grammar chooser, and stochastic rejection sampling parameters.
    void set_stop_tokens(const std::vector<int>& stops);
    void set_chooser(mtp_chooser_t fn);
    void set_sampling(const mtp_sampling_params& params);

    /// \brief Run one MTP speculative cycle on `m` (draft -> batch-K verify -> accept/reject -> O(1) rollback).
    /// \param seed_token Last already-committed token to feed as verify batch[0]
    /// \param max_draft  Upper bound on draft tokens for this cycle
    /// \param out_tokens Appends committed token IDs (1 .. K)
    /// \param out_logits Optional [VOCAB] fp32 logits of the last committed token
    /// \return Number of committed tokens (>= 1), or 0 if speculation declined this step
    int speculate(model& m, int seed_token, int max_draft, std::vector<int>& out_tokens, float* out_logits);

    uint64_t last_prime_us() const;
    uint64_t cycles() const;
    std::string stats() const;

private:
    struct Impl;
    std::unique_ptr<Impl> p_;
};

}  // namespace q4m
