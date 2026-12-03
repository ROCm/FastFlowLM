// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file qwen3_5vl_speculate.hpp
/// \brief qwen3.5-dflash2: the DFlash2 drafter and the 8-row verify of the decode engine.
///
/// Everything runs in ONE hardware context, verify.xclbin
/// (FLM_Xclbin/Qwen3_5/verify_switches), whose apps are switched by control
/// packets (qwen3_5_verify.switches): the delta-net verify layer, the attention
/// verify layer, the 8-token Q4_K lm_head and the drafter's matrix products.
/// The verify layers run on the decode engine's own weight, norm and cache BOs;
/// the activations of the 32 layers chain through one BO of 7 slots of 8 rows
/// (`xbo`), and five of the slots are the drafter's taps.
///
/// A cycle: the drafter catches up on the taps since its last extend and drafts
/// 7 tokens; the 32 layers run on [last token, 7 drafts]; the lm_head scores the
/// 8 rows; the agreeing prefix plus the first differing token is committed. The
/// delta-net layers only read their state, which the host then folds over the
/// committed tokens (verify/gdn_replay.hpp); the attention layers append 8 K/V
/// rows, the rows past the commit are zeroed.
#pragma once

#include <array>   // before npu_utils.hpp, which uses std::array
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "buffer.hpp"
#include "npu_utils/npu_utils.hpp"
#include "qwen3_5vl_launch.hpp"
#include "speculate/dflash2_draft.hpp"
#include "speculate/dflash2_matmul.hpp"
#include "typedef.hpp"
#include "verify/attn_sequence.hpp"
#include "verify/gdn_sequence.hpp"
#include "verify/lm8.hpp"

struct qwen35_spec {
    static constexpr int D = qwen35_dflash2::D;
    static constexpr int NTAP = qwen35_dflash2::NTAP;
    static constexpr int R = qwen35_dflash2::BLOCK;   ///< verify rows
    static constexpr int TAP_WINDOW = 2048;           ///< positions of taps kept
    static constexpr int TAP_LAYER[NTAP] = {1, 9, 16, 23, 28};   ///< hidden_states[2, 10, 17, 24, 29]

    // ---- the drafter ----
    std::unique_ptr<qwen35_dflash2::drafter> df;
    std::unique_ptr<qwen35_dflash2::npu_matmul> df_mm;
    std::vector<float> mask_emb, anchor_emb, ext;
    bool df_broken = false;
    bool df_reset_pending = true;

    // ---- taps: [TAP_WINDOW][NTAP][D] bf16 ring, positions [lo, hi) valid ----
    std::vector<uint16_t> taps;
    int tap_lo = 0, tap_hi = 0;
    uint16_t* tap_row(int pos) { return taps.data() + (size_t)(pos % TAP_WINDOW) * NTAP * D; }

    // ---- the verify ----
#if !defined(FLM_USE_HRX)
    npu_app_manager* vmgr = nullptr;
    qwen3_5vl_launch vll{{"cold_gdn", "gdn_then_attn", "attn_then_gdn", "attn_then_lm8", "lm8_then_gdn", "draft_then_gdn",
                          "gdn_then_draft"},
                         "QWEN35_VERIFY"};
    q35v::gdn_layout gl;
    q35v::attn_layout al;
    std::vector<npu_app> gdn_apps;          ///< one per (x in, x out) slot pair
    std::vector<xrt::run> gdn_runs;         ///< per layer (attention layers: empty)
    std::vector<buffer<bf16>> aux;          ///< per delta-net layer: the verify aux BO
    npu_app attn_app;
    std::vector<buffer<bf16>> rope;         ///< per attention layer: | cos|sin per row | q_norm | k_norm |
    std::unique_ptr<q35v::lm8> lm;
    buffer<bf16> xbo;                       ///< 7 slots of R x D
#endif
    bool ready = false;
    bool kv_host_ok = false;                ///< the delta-net caches' host copies are current

    // ---- the speculation API's state ----
    std::vector<int> stop_tokens;
    std::function<int(int, const float*, int)> chooser;
    std::vector<float> logits;              ///< [R][VOCAB], rows decoded on demand
    int logit_rows = 0, logit_done = 0;
    bool prime_pending = false;
    uint64_t last_prime_us = 0;

    struct counters {
        uint64_t cycles = 0, drafted = 0, accepted = 0, tokens = 0, declines = 0, restarts = 0;
        uint64_t hist[R] = {};
        uint64_t extend_us = 0, extend_rows = 0, draft_us = 0, verify_us = 0, commit_us = 0, cycle_us = 0;
        uint64_t prime_us = 0, prime_cycles = 0, prime_rows = 0;
        uint64_t layers_us = 0, lm_us = 0;  ///< of verify: the 32-layer window, the lm_head window
        /// host parts: before the layers window (embeddings, rope, sequences, runlist), around the lm_head window
        /// (read x, norm + pack | read y + argmax), of the commit (read the delta-net arenas, replay, write S back)
        uint64_t prep_us = 0, pack_us = 0, lm_read_us = 0, c_read_us = 0, c_replay_us = 0, c_write_us = 0;
    } sc;
};
