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
/// the activations of the 32 layers chain through one BO of 2 + taps slots of
/// 8 rows (`xbo`; 7 on the 4B, 10 on the 9B), the slots after the first two the
/// drafter's taps.
///
/// A cycle: the drafter catches up on the taps since its last extend and drafts
/// 7 tokens; the 32 layers run on [last token, 7 drafts]; the lm_head scores the
/// 8 rows; the agreeing prefix plus the first differing token is committed. The
/// delta-net layers only read their state, which the host then folds over the
/// committed tokens (verify/gdn_replay.hpp); the attention layers append 8 K/V
/// rows, the rows past the commit are zeroed.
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
#include "qwen3_5vl_launch.hpp"
#include "qwen3_5vl_prime.hpp"
#include "speculate/dflash2_draft.hpp"
#include "speculate/dflash2_matmul.hpp"
#include "typedef.hpp"
#include "verify/attn_sequence.hpp"
#include "verify/gdn_sequence.hpp"
#include "verify/lm8.hpp"

/// one host thread: a cycle's delta-net commit runs on it while the next cycle drafts on the NPU
class qwen35_commit_worker {
public:
    qwen35_commit_worker() = default;
    qwen35_commit_worker(const qwen35_commit_worker&) = delete;
    qwen35_commit_worker& operator=(const qwen35_commit_worker&) = delete;
    /// a posted job still runs before the thread ends
    ~qwen35_commit_worker() {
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

struct qwen35_spec {
    static constexpr int R = qwen35_dflash2::BLOCK;   ///< verify rows
    static constexpr int TAP_WINDOW = 2048;           ///< positions of taps kept

    // ---- the target's taps and the verify's activation slots (spec_load, from the drafter's config) ----
    int D = 0, NTAP = 0;                    ///< the hidden size, the drafter's taps
    std::vector<int> tap_layer;             ///< the target layers whose outputs are the taps (4B: 1, 9, 16, 23, 28; 9B: 1, 5, .. 29)
    int slots = 0;                          ///< xbo's slots of R x D: S0, S1 carry the layers, the rest hold the taps
    size_t LD = 0;                          ///< R x D
    std::vector<int> layer_in, layer_out;   ///< per layer: the slot of x in, of h out
    std::vector<int> tap_slot;              ///< per tap: its slot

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
    qwen3_5vl_launch vll{{"cold_draft", "gdn_then_attn", "attn_then_gdn", "attn_then_lm8", "lm8_then_gdn", "draft_then_gdn"},
                         "QWEN35_VERIFY"};
    q35v::gdn_layout gl;
    q35v::attn_layout al;
    std::vector<npu_app> gdn_apps;          ///< one per (x in, x out) slot pair
    std::vector<xrt::run> gdn_runs;         ///< per layer (attention layers: empty)
    std::vector<buffer<bf16>> aux;          ///< per delta-net layer: the verify aux BO
    npu_app attn_app;
    std::vector<xrt::run> attn_runs;        ///< per attention layer, for the sequence of attn_pos (other layers: empty)
    int attn_pos = -1, attn_gidx = -1;      ///< the position the attention sequence and the rope rows were made for
    std::vector<buffer<bf16>> rope;         ///< per attention layer: | cos|sin per row | q_norm | k_norm |
    std::unique_ptr<q35v::lm8> lm;
    std::unique_ptr<qwen3_5vl_prime> prime;   ///< the prompt prime on the prefill mm context (null: 8 rows at a time)
    int prime_min_rows = 64;                  ///< QWEN35_PRIME_MIN_ROWS: shorter prompts prime 8 rows at a time
    bool prime_check = false;                 ///< QWEN35_PRIME_CHECK=1: DIAG, compare with the 8-row prime
    buffer<bf16> xbo;                       ///< `slots` slots of R x D
#endif
    bool ready = false;
    bool kv_host_ok = false;                ///< the delta-net caches' host copies are current (once the commit job is done)

    // ---- the delta-net commit: on the worker, under the next cycle's draft; every state access waits for it ----
    bool commit_sync = false;               ///< QWEN35_COMMIT_SYNC=1: the commit runs in the cycle
    int commit_threads = 8;                 ///< the worker's OpenMP team (QWEN35_COMMIT_THREADS): 8 ends the job sooner, so it slows the draft less
    bool commit_failed = false;
    bool ctx_stale = false;                 ///< the decode sequence is behind the context length (rebuilt on settle)
    uint64_t job_read_us = 0, job_replay_us = 0, job_write_us = 0, job_attn_us = 0;   ///< the last job's parts, written by the worker

    // ---- the speculation API's state ----
    std::vector<int> stop_tokens;
    std::function<int(int, const float*, int)> chooser;
    std::vector<float> logits;              ///< [R][VOCAB], rows decoded on demand
    int logit_rows = 0, logit_done = 0;
    bool prime_pending = false;
    uint64_t last_prime_us = 0;

    // ---- per reply (from the prompt's prefill): one token at a time once speculation is slower than that ----
    int fb_cycles = 8;                      ///< cycles before the check (QWEN35_FALLBACK_CYCLES; 0: never)
    float fb_min = 2.0f;                    ///< tokens per cycle below which a cycle is slower than one-token decode, at a short context (QWEN35_FALLBACK_MIN); see fallback_min()
    float fb_cost[4] = {93.0f, 7.95f, 49.0f, 1.26f};   ///< cycle ms = [0] + [1] k, one-token step ms = [2] + [3] k, k = context / 1000: the 4B (the 9B: spec_load)
    int reply_cycles = 0, reply_tokens = 0;
    bool reply_off = false;

    struct counters {
        uint64_t cycles = 0, drafted = 0, accepted = 0, tokens = 0, declines = 0, restarts = 0;
        uint64_t fallback_replies = 0, fallback_steps = 0;   ///< replies switched to one-token decode, and their steps
        uint64_t hist[R] = {};
        uint64_t extend_us = 0, extend_rows = 0, draft_us = 0, verify_us = 0, commit_us = 0, cycle_us = 0;
        uint64_t prime_us = 0, prime_cycles = 0, prime_rows = 0;
        uint64_t forced = 0, forced_rows = 0, forced_us = 0;   ///< prefills run as one verify block (spec_force)
        uint64_t layers_us = 0, lm_us = 0;  ///< of verify: the 32-layer window, the lm_head window
        /// host parts: before the layers window (embeddings, rope, sequences, runlist), around the lm_head window
        /// (read x, norm + pack | read y + argmax), of the commit (read the delta-net arenas, replay, write S back)
        uint64_t prep_us = 0, pack_us = 0, lm_read_us = 0, c_read_us = 0, c_replay_us = 0, c_write_us = 0;
        uint64_t c_wait_us = 0;             ///< the verify waiting for the previous commit job
        uint64_t c_attn_us = 0, attn_misses = 0;   ///< the job making the next cycle's attention runs; cycles that made them inline
        uint64_t lp_gdn_us = 0, lp_attn_us = 0, lp_sw_us = 0;   ///< QWEN35_VERIFY_LAYER_PROF=1 (DIAG): per kind, one runlist per run
        double d_dyn = 0, d_attn = 0, d_mm = 0, d_elem = 0, d_lm = 0, d_sel = 0;   ///< draft phases, seconds (drafter::phases)
    } sc;

    qwen35_commit_worker cw;                ///< last member: it ends, finishing its job, before the rest
};
