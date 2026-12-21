// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file muse_glimmer_speculate.hpp
/// \brief muse-glimmer1.5-dflash2: the DFlash2 drafter and the 8-row verify of the decode engine.
///
/// Everything runs in ONE hardware context, verify.xclbin (FLM_Xclbin/MuseGlimmer/verify_switches), whose apps
/// are switched by control packets (muse_verify.switches): the 8-row verify layer (vl), the 8-token Q4_K lm_head
/// (lm8) and the drafter's matrix products (draft). The verify layers run on the decode engine's own weight, norm
/// and cache BOs. The activations of the 52 layers chain through one BO of 53 slots of 8 rows (`xbo`): layer i
/// reads slot i and writes slot i + 1, so slot 0 holds the block's normed embeddings, slot 52 the last layer's
/// output (the lm_head's x) and slot tap_layer[k] + 1 the drafter's tap k.
///
/// A cycle: the drafter catches up on the taps since its last extend and drafts 7 tokens; the 52 layers run on
/// [last token, 7 drafts], writing their 8 K/V rows in place; the lm_head scores the 8 rows; the agreeing prefix
/// plus the first differing token is committed. The K/V rows past the commit are left as they are: the next
/// cycle's verify writes them again before it reads them, and spec_settle() zeroes what is still above the
/// context before anything else reads the caches (the decode engine's invariant: rows at or past the context are
/// zero).
#pragma once

#include <array>   // before npu_utils.hpp, which uses std::array
#include <condition_variable>
#include <cstdint>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "buffer.hpp"
#include "npu_utils/npu_utils.hpp"
#include "muse_glimmer_vision_launch.hpp"
#include "speculate/dflash2_draft.hpp"
#include "speculate/dflash2_matmul.hpp"
#include "typedef.hpp"
#include "verify/muse_lm8.hpp"
#include "verify/muse_verify_sequence.hpp"
#include "utils/hybrid_state.hpp"

/// a prefix-cache state of the engine with a drafter: the K/V rows and the drafter's context, so a restore drafts what
/// the saved sequence would (filled -1: none saved, the drafter starts over)
struct FLM_ENGINE_LOCAL muse_saved_state : hybrid_engine_state {
    using hybrid_engine_state::hybrid_engine_state;
    muse_dflash2::drafter::context df;

protected:
    bool save_more(state_out& out) const override {
        out.pod(df.base).pod(df.filled).vec(df.kv);
        return out.ok();
    }
    bool load_more(state_in& in) override {
        in.pod(df.base).pod(df.filled).vec(df.kv);
        return in.ok();
    }
};

/// one host thread: a cycle's commit job (the next cycle's verify sequences, runs and rope rows) runs on it while
/// the next cycle drafts on the NPU
class muse_commit_worker {
public:
    muse_commit_worker() = default;
    muse_commit_worker(const muse_commit_worker&) = delete;
    muse_commit_worker& operator=(const muse_commit_worker&) = delete;
    /// a posted job still runs before the thread ends
    ~muse_commit_worker() {
        {
            std::lock_guard<std::mutex> g(m_);
            quit_ = true;
        }
        cv_.notify_all();
        if (th_.joinable()) th_.join();
    }
    /// runs `job` on the thread; the previous job must have been waited for
    void post(std::function<void()> job) {
        if (!th_.joinable()) th_ = std::thread([this] { loop(); });
        {
            std::lock_guard<std::mutex> g(m_);
            job_ = std::move(job);
            pending_ = true;
        }
        cv_.notify_all();
    }
    /// waits for the posted job, if any, and rethrows its exception
    void wait() {
        std::unique_lock<std::mutex> g(m_);
        cv_.wait(g, [this] { return !pending_; });
        if (err_) {
            std::exception_ptr e = err_;
            err_ = nullptr;
            std::rethrow_exception(e);
        }
    }

private:
    void loop() {
        std::unique_lock<std::mutex> g(m_);
        for (;;) {
            cv_.wait(g, [this] { return quit_ || pending_; });
            if (!pending_) return;
            std::function<void()> job = std::move(job_);
            job_ = nullptr;
            g.unlock();
            std::exception_ptr e;
            try {
                job();
            } catch (...) {
                e = std::current_exception();
            }
            g.lock();
            err_ = e;
            pending_ = false;
            cv_.notify_all();
        }
    }
    std::thread th_;
    std::mutex m_;
    std::condition_variable cv_;
    std::function<void()> job_;
    std::exception_ptr err_;
    bool pending_ = false, quit_ = false;
};

struct muse_spec {
    static constexpr int R = muse_dflash2::BLOCK;   ///< verify rows
    static constexpr int TAP_WINDOW = 2048;         ///< positions of taps kept

    // ---- the target's taps and the verify's activation slots (spec_load, from the drafter's config) ----
    int D = 0, NTAP = 0;                    ///< the hidden size, the drafter's taps
    std::vector<int> tap_layer;             ///< the target layers whose outputs are the taps (1, 13, 25, 37, 49)
    int slots = 0;                          ///< xbo's slots of R x D: layers + 1
    size_t LD = 0;                          ///< R x D

    // ---- the drafter ----
    std::unique_ptr<muse_dflash2::drafter> df;
    std::unique_ptr<muse_dflash2::npu_matmul> df_mm;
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
    muse_vision_launch vll{{"cold_draft", "draft_then_vl", "vl_then_lm8", "lm8_then_draft"}, "MUSE_VERIFY"};
    npu_app vl_swa, vl_full;                ///< the verify layer's two sequences: sliding-window layers, global ones
    std::vector<xrt::run> vl_runs;          ///< per layer, for the sequences of vl_pos
    int vl_pos = -1;                        ///< the position the sequences, runs and rope rows were made for
    uint32_t vl_max = 0;                    ///< the MAX_L they were made for (update_max_length remakes the verify)
    std::vector<buffer<bf16>> vrope;        ///< per layer: | cos|sin per row (R rows) | q_norm | k_norm |
    std::unique_ptr<muse_verify::muse_lm8> lm;
    buffer<bf16> xbo;                       ///< `slots` slots of R x D
#endif
    bool ready = false;

    // ---- the commit: the next cycle's verify runs, on the worker under the next draft; every cache access waits ----
    bool commit_sync = false;               ///< MUSE_COMMIT_SYNC=1: the job runs in the cycle
    bool commit_failed = false;
    bool ctx_stale = false;                 ///< the decode sequence is behind the context length (rebuilt on settle)
    size_t dirty_hi = 0;                    ///< K/V rows [context, dirty_hi) hold verify rows past the commit (zeroed on settle)
    uint64_t job_vl_us = 0;                 ///< the last job's time, written by the worker

    // ---- the speculation API's state ----
    std::vector<int> stop_tokens;
    std::function<int(int, const float*, int)> chooser;
    std::vector<float> logits;              ///< [R][VOCAB], soft capped, rows decoded on demand
    int logit_rows = 0, logit_done = 0;

    // ---- per reply (from the prompt's prefill): one token at a time once speculation is slower than that ----
    int fb_cycles = 8;                      ///< cycles before the check (MUSE_FALLBACK_CYCLES; 0: never)
    float fb_min = 1.5f;                    ///< tokens per cycle below which a cycle is slower than one-token decode, at a short context (MUSE_FALLBACK_MIN)
    /// cycle ms = [0] + [1] k, one-token step ms = [2] + [3] k, k = context / 1000 (MUSE_FALLBACK_COST). Engine fit:
    /// cycle ~360 ms short, ~400 at 1K, ~455 at 2.3-4.9K (bounded from above); step 288 ms short, 293 at 4.8K
    float fb_cost[4] = {360.0f, 30.0f, 288.0f, 1.2f};
    int reply_cycles = 0, reply_tokens = 0;
    bool reply_off = false;

    struct counters {
        uint64_t cycles = 0, drafted = 0, accepted = 0, tokens = 0, declines = 0, restarts = 0;
        uint64_t fallback_replies = 0, fallback_steps = 0;   ///< replies switched to one-token decode, and their steps
        uint64_t hist[R] = {};
        uint64_t extend_us = 0, extend_rows = 0, draft_us = 0, verify_us = 0, commit_us = 0, cycle_us = 0;
        uint64_t layers_us = 0, lm_us = 0;  ///< of verify: the 52-layer window, the lm_head window
        /// host parts: before the layers window (embeddings, rope, sequences, runlist), around the lm_head window
        /// (read x, norm + pack | read y + argmax)
        uint64_t prep_us = 0, pack_us = 0, lm_read_us = 0;
        uint64_t c_wait_us = 0;             ///< the verify waiting for the previous commit job
        uint64_t c_vl_us = 0, vl_misses = 0;   ///< the job making the next cycle's verify runs; cycles that made them inline
        uint64_t settle_zero = 0, settle_rows = 0;   ///< settles that zeroed rows past the context, and the rows
        double d_dyn = 0, d_attn = 0, d_mm = 0, d_elem = 0, d_lm = 0, d_sel = 0;   ///< draft phases, seconds (drafter::phases)
    } sc;

    muse_commit_worker cw;                  ///< last member: it ends, finishing its job, before the rest
};
