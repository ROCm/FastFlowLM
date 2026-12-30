// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file qwen4_moe_npu_detail.hpp
/// \brief qwen4_moe_npu::Impl
#pragma once
#include <condition_variable>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#include "models/qwen4_moe/qwen4_moe_npu.hpp"
#include "qwen4_moe_decode.hpp"
#include "qwen4_moe_host.hpp"
#include "qwen4_moe_image.hpp"
#include "qwen4_moe_pool.hpp"
#include "qwen4_moe_prefill.hpp"
#include "qwen4_moe_verify.hpp"
#include "speculate/dflash2_draft.hpp"
#include "utils/hybrid_state.hpp"

namespace q4m {

/// \brief one persistent thread that runs the host model's compute.
///        Each thread that opens an OpenMP region becomes the master of its own team; a server calls the engine from
///        whichever io thread holds the request, so without this every io thread grows a team of its own. Here there
///        is one master, hence one team, for the engine's lifetime.
class compute_thread {
public:
    compute_thread() : th([this] { this->loop(); }) {}
    ~compute_thread() {
        {
            std::lock_guard<std::mutex> g(this->m);
            this->quit = true;
        }
        this->cv.notify_all();
        this->th.join();
    }
    compute_thread(const compute_thread&) = delete;
    compute_thread& operator=(const compute_thread&) = delete;

    /// \brief run f on the compute thread and wait for it; an exception of f is rethrown here
    void call(std::function<void()> f) {
        std::unique_lock<std::mutex> l(this->m);
        this->job = std::move(f);
        this->error = nullptr;
        this->done = false;
        this->cv.notify_all();
        this->cv.wait(l, [this] { return this->done; });
        if (this->error) std::rethrow_exception(this->error);
    }

private:
    void loop() {
        pin_part(0);   // part 0 of the pool's jobs is this thread's (qwen4_moe_pool.hpp)
        std::unique_lock<std::mutex> l(this->m);
        for (;;) {
            this->cv.wait(l, [this] { return this->quit || this->job; });
            if (this->quit) return;
            std::function<void()> f = std::move(this->job);
            this->job = nullptr;
            l.unlock();
            std::exception_ptr e;
            try {
                f();
            } catch (...) {
                e = std::current_exception();
            }
            l.lock();
            this->error = e;
            this->done = true;
            this->cv.notify_all();
        }
    }

    std::mutex m;
    std::condition_variable cv;
    std::function<void()> job;
    std::exception_ptr error;
    bool done = false, quit = false;
    std::thread th;   // last: started after the members it uses
};

/// \brief the flm_state of this engine (flm_state_api.h): the host model's snapshot and the image rows of its tokens
///        from kv_from on (the rows a host replay of the sequence needs)
struct saved_context {
    static constexpr uint32_t MAGIC = 0x5134534du;
    /// \brief native packed plane4 KV chunks (snapshot::packed); bf16 states use q4m::tq4::kKvRowsBf16
    static constexpr uint32_t kKvPackedPlane4 = 0x50345034u;  // "P4P4"
    uint32_t magic = MAGIC;
    // dense bf16 snapshot ABI for the bf16 cache, native packed plane4 chunks for
    // the plane4 cache; the source word records which cache produced the rows so
    // a plane4/bf16 state cannot be mixed.
    uint32_t kv_format = 0;
    uint32_t kv_source = 0;
    snapshot snap;
    std::vector<u16> rows;   // [image tokens among tokens[kv_from, length)][D] bf16
    q4m_dflash2::drafter::context df;   // the drafter's context at `length` (none: the drafter starts over after it)
};

}  // namespace q4m

struct qwen4_moe_npu::Impl {
    LM_Config config;
    npu_xclbin_manager* npu = nullptr;
    qwen4_moe_npu* parent = nullptr;   // the vision tower reads its preprocessing parameters
    int MAX_L = 0;

    q4m::model model;
    // the matrix products on the NPU (null: the host); prefill reads the decode's weight buffers, so it goes first
    std::unique_ptr<q4m::npu_decode> dec;
    std::unique_ptr<q4m::npu_prefill> pre;
    // the verify of a speculative block (8 rows) on verify.xclbin: built with the drafter, on the decode's buffers
    std::unique_ptr<q4m::npu_verify8> ver;
    // the times the backends may still be made again after an NPU run that did not complete (Q4M_NPU_REBUILDS,
    // default 2, in a row: a pass that completes on the NPU gives them all back; -1: not read yet)
    int rebuilds_left = -1;
    // the vision tower (null: a text-only package); the image rows of the whole sequence, for a host replay
    std::unique_ptr<Qwen4_MOEVLImageEncoder> vision;
    std::vector<q4m::u16> seq_rows;   // [image tokens so far][D] bf16
    std::vector<float> logits_f32;
    buffer<bf16> logits;   // vocab_size; forward() / prefill() return a view of it

    std::unique_ptr<q4m::saved_context> legacy;   // checkpoint()'s copy

    // ---- speculation (DFlash2) ----
    static constexpr int BLOCK = q4m_dflash2::BLOCK;
    static constexpr int TAP_ROW = q4m::model::N_TAP * q4m::D;   // floats of one position's taps
    static constexpr int TAP_WINDOW = 2048;                       // the drafter's sliding window
    std::unique_ptr<q4m_dflash2::drafter> df;   // null: no draft package (or it failed to load)
    bool df_broken = false;          // a drafter or verify run failed: decode one token at a time from then on
    bool df_reset_pending = false;   // the sequence changed under the drafter (a restore): it starts over
    // the taps of positions [taps_lo, taps_hi) not in the drafter yet ([TAP_WINDOW][N_TAP][D]): the prompt's last
    // TAP_WINDOW positions and the tokens forward() ran; a verify's rows go to the drafter in the same cycle
    std::vector<float> taps;
    int taps_lo = 0, taps_hi = 0;
    std::vector<float> df_anchor_emb, df_mask_emb, spec_head, spec_logits;
    int spec_logit_rows = 0;
    bool spec_prime_pending = false;   // a prefill ran since the last cycle: its taps' extend is prompt work
    uint64_t spec_last_prime_us = 0;
    std::vector<int> stop_tokens;
    std::function<int(int, const float*, int)> spec_chooser;
    struct spec_counters {
        uint64_t cycles = 0, drafted = 0, accepted = 0, tokens = 0, declines = 0, restarts = 0;
        uint64_t prime_cycles = 0, prime_rows = 0, prime_us = 0, extend_rows = 0;
        uint64_t extend_us = 0, draft_us = 0, verify_us = 0, commit_us = 0, cycle_us = 0;
        uint64_t hist[BLOCK] = {};
        uint64_t guarded = 0;   // speculate() calls the guard turned down: the caller decoded one token instead
    } sc;
    // Adaptive guard (see guard_allows): a cycle is only worth it while it commits more tokens than plain decoding would
    // in its time. FLM_DFLASH_GUARD=0 always speculates.
    static constexpr double GUARD_START = 3.0, GUARD_BREAK_EVEN = 1.9;
    struct spec_guard_t {
        bool off = false;
        double ema_tokens = GUARD_START;   // running mean of the tokens a full block commits, optimistic per prompt
        int plain_since = 0;               // forward() calls since the last cycle (probe trigger)
    } guard;
    q4m::compute_thread compute;   // runs model.run(); see compute_thread

    Impl(LM_Config config, npu_xclbin_manager* npu, qwen4_moe_npu* parent, int MAX_L);
    ~Impl();

    /// \brief after the load: the decode and prefill backends from xclbins/<model>/ (Q4M_NPU_DECODE=0: decode and
    ///        prefill on the host, Q4M_NPU_PREFILL=0: prefill on the host)
    void make_backends();
    /// \brief the host takes every product from now on
    void drop_backends(const std::string& why);
    /// \brief an NPU run did not complete (why): the backends (and the verify) are made again on new hw contexts while
    ///        rebuilds are left; false: they could not be, and the host takes every product from now on
    bool rebuild_backends(const std::string& why);
    /// \brief model.run() of n tokens into logits_f32 on the compute thread. An NPU run that does not complete makes
    ///        the backends again (the host takes over when it cannot), which replay the context and run the tokens again.
    /// \param pos null (text positions) or [n][3] M-RoPE positions; rows: the image tokens' rows, appended to seq_rows;
    ///        next: the next text position after these tokens (-1: the last one's + 1)
    void run(const int* ids, int n, const int* pos = nullptr, const std::vector<q4m::u16>& rows = {}, int next = -1);
    /// \brief on the compute thread: the vision tower's rows of the payload's images and the M-RoPE positions of ids
    ///        (empty: a text prompt). Image k's grid_h * grid_w / 4 tokens sit at (t, t + row, t + col) of its merged
    ///        grid; the text after it continues at t + max(grid_h, grid_w) / 2, which `next` gets after the last id.
    void image_inputs(const std::vector<int>& ids, const qwen4_moe_image_payload_t* payload, std::vector<int>& pos,
                      std::vector<q4m::u16>& rows, int& next);

    /// \brief after the load: the drafter of config draft_model_path (FLM_DFLASH_PATH overrides, FLM_DFLASH=0 skips it)
    ///        and the verify backend; a warning and plain decoding when either is missing
    void load_drafter();
    /// \brief the taps of the run of n tokens at the current position go to `taps` (nullptr: the run leaves none)
    float* tap_sink_for(int n);
    /// \brief the sequence is now L tokens the drafter did not see run: it starts over from there
    void forget_drafter_context(int L);
    /// \brief the drafter's context up to pos: the kept taps go in (or it starts over at pos); returns the rows extended
    int sync_drafter(int pos);
    /// \brief whether the next cycle can beat plain decoding, by the running mean of the tokens per cycle
    bool guard_allows() const;
    /// \brief one speculate() on the compute thread
    void speculate_cycle(int last_token, int max_draft, std::vector<int>& out);
    std::string spec_stats_line() const;
    std::string spec_timing_block() const;

    /// \brief logits_f32 -> logits
    buffer<bf16>& publish_logits();
    /// \brief the live context into c, rows from kv_from on; returns its length
    int read_context(q4m::saved_context& c, int kv_from);
    /// \brief c back into the engine (rows_only: only the rows it holds); the rows before its kv_from must be live.
    ///        Returns its length, -1 if it does not fit.
    int write_context(const q4m::saved_context& c, bool rows_only);
};
