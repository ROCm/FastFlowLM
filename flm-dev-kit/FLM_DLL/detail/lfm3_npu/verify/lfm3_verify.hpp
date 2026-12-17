// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.

/// \file lfm3_verify.hpp
/// \brief LFM3 DSpark verification state and the 8-row output head.
#pragma once

#include "../speculate/dspark_draft.hpp"
#include "npu_utils/npu_utils.hpp"
#include "utils/hybrid_state.hpp"

namespace lfm3_dspark {

struct verify_workspace;

class block_verifier {
public:
    block_verifier(npu_xclbin_manager& manager, const std::string& xclbin);
    ~block_verifier();

    /// \brief Project 8 contiguous activation rows against a band of the base layer's Q4_0 BO.
    void run(buffer<u8>& weights, size_t weight_offset, int cols, int rows, const uint16_t* input, uint16_t* output);
    /// \brief Run up_gate, fused AVX-512 SwiGLU directly from y into x, and down_proj.
    void run_ffn_glu_down(buffer<u8>& weights, size_t upgate_offset, size_t down_offset,
                          const uint16_t* input, uint16_t* output);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

class output_head {
public:
    output_head(npu_xclbin_manager& npu, const std::string& xclbin, const uint8_t* weights, const bf16* norm);
    buffer<bf16> run(const bf16* hidden, int rows = kBlockSize);
    /// \brief Run lm_head_8 and unpack `rows` rows into an internal reusable buffer.
    bf16* run_unpacked(const bf16* hidden, int rows);
    void argmax(const bf16* hidden, int rows, std::array<int, kBlockSize>& out);

private:
    void run_raw(const bf16* hidden);
    void unpack_rows(bf16* dst, int rows) const;

    npu_app app_;
    buffer<bf16> x_, y_, unpacked_;
    buffer<uint8_t> weights_;
    flm_rt::run run_;
};

struct FLM_ENGINE_LOCAL saved_state : hybrid_engine_state {
    using hybrid_engine_state::hybrid_engine_state;
    std::vector<uint16_t> taps;    ///< rows [kv_from, context_length) when the target history was captured

protected:
    bool save_more(state_out& out) const override { out.vec(taps); return out.ok(); }
    bool load_more(state_in& in) override { in.vec(taps); return in.ok(); }
};

struct speculation {
    explicit speculation(const std::string& package_dir);
    ~speculation();

    drafter draft;
    std::unique_ptr<output_head> lm8;
    std::unique_ptr<block_verifier> verify;
    std::unique_ptr<verify_workspace> workspace;
    std::vector<uint16_t> conv_candidate;
    bool capture_verify_taps = false;
    std::vector<uint16_t> taps;    ///< committed prefix, plus space for the current target pass
    int tap_length = 0;
    int max_draft = kMaxDraft;
    float min_confidence = 0;
    static constexpr int kPlainSampleTokens = 8;

    int single_remaining = 0;      ///< Cooldown steps on plain decode after sustained low acceptance.
    int low_cycles = 0;            ///< Consecutive cycles below single-token throughput.
    double plain_ms = 0;           ///< Mean single-token latency over the last kPlainSampleTokens cooldown steps.
    double plain_sum_ms = 0;       ///< Latency accumulator for the active cooldown window.
    int plain_samples = 0;         ///< Samples accumulated in plain_sum_ms.
    double cycle_ms = 0;           ///< EMA of draft+verify latency (excluding prompt tap extend).
    double accepted_rows = 0;      ///< EMA of committed tokens per cycle.
    uint64_t last_prime_us = 0;    ///< Prompt-phase tap projection duration of the last speculate().
    bool tap_gap_logged = false;   ///< One-time notice logged when a restored state lacks draft taps.
};

}  // namespace lfm3_dspark
