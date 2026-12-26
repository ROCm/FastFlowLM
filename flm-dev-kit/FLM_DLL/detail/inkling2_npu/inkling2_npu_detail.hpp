// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file inkling2_npu_detail.hpp
/// \brief inkling2_npu::Impl
#pragma once
#include <atomic>
#include <condition_variable>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#include "models/inkling2/inkling2_npu.hpp"
#include "inkling2_fused.hpp"
#include "inkling2_host.hpp"
#include "inkling2_lm_head.hpp"
#include "inkling2_lmh8.hpp"
#include "inkling2_prefill.hpp"
#include "inkling2_verify8.hpp"
#include "inkling2_vision.hpp"
#include "speculate/dflash2_draft.hpp"
#include "speculate/dflash2_matmul.hpp"

/// \brief one persistent thread that runs the host model's compute.
///        Each thread that opens an OpenMP region becomes the master of its own team; a server
///        calls the engine from whichever io thread holds the request, so without this every io
///        thread grew a team of its own and decode fell from ~16 to ~10 tok/s once three teams
///        existed. Here there is one master, hence one team, for the engine's lifetime.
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

struct FLM_ENGINE_LOCAL inkling2_npu::Impl {
    LM_Config config;
    npu_xclbin_manager* npu = nullptr;
    int MAX_L = 0;

    inkling2_host::model model;
    std::unique_ptr<inkling2_prefill> prefill;   // the prompt matmuls on the NPU (null: on the host)
    // decode on the NPU (null: on the host). The host model keeps the sequence state; the first NPU token loads it
    // to the device, and the tokens the NPU runs go back to the host (sync_host) before anything else reads it.
    std::unique_ptr<inkling2_fused> fused;
#if defined(FLM_USE_HRX)
    // HRX has no control-packet switches: the standalone lm_head.xclbin runs as its own npu_app (null: host lm_head)
    std::unique_ptr<inkling2_lm_head> lmh;
#endif
    bool on_device = false;       // the device has the newest state (the host's is behind by dev_ids)
    std::atomic<bool> npu_faulted{false};   // a hard NPU run failed: no automatic dispatch until a new request/reinit
    // HRX hard-error recovery budget for the current request: a failed decode/verify may
    // recreate the HRX context up to this many times before settling on the host fallback.
    static constexpr uint32_t MAX_HRX_RECOVERIES = 3;
    uint32_t hrx_recoveries = 0;
    std::vector<int> dev_ids;     // the tokens run on the device since its state was the host's
    std::vector<float> fused_x;   // the last token's final-normed x
    std::vector<float> logits_f32;
    buffer<bf16> logits;   // vocab_size; forward() / prefill() return a view of it

    // the image tower (null: no vision_weight.q4nx, or INKLING2_VISION=0). The matrix products and the attention go to the
    // NPU from the first image on (INKLING2_VISION_NPU=0 keeps them on the host)
    std::unique_ptr<inkling2_vision::tower> vision;
    bool vision_npu_tried = false;

    // speculation: the drafter's taps, and the convolution states before each token of the last verify
    inkling2_host::tap_sink taps;
    std::vector<float> verify_conv;   // [VERIFY_ROWS + 1][conv_floats]: state before token i; [VERIFY_ROWS] = after all
    std::vector<float> verify_hx, verify_raw, verify_tp;   // verify scratch: host lm_head input/raw logits and taps
    int verify_base = -1;             // position before that verify (-1: none to roll back)
    // the batched verifier on the NPU (built at the first verify; null: verify on the host, one token at a time)
    std::unique_ptr<inkling2_verify8> v8;
    std::unique_ptr<inkling2_lmh8> lmh8;
    bool v8_tried = false;
    bool v8_created = false;          // verify was built before: recreate it after a hard HRX reset
    bool v8_active = false;           // the last verify ran on the NPU: rollback() commits `keep` rows there
    // the slow-verify warning: running mean of the verify's A-run time against the calibrated quiet time (see verify())
    double a_mean = 0;
    int a_seen = 0;
    bool a_warned = false;

    // ---- speculative decoding: the DFlash2 drafter (null: no draft package, FLM_DFLASH=0, or it failed to load) ----
    std::unique_ptr<dflash2::npu_matmul> df_mm;   // the drafter's NPU backend; before df, which uses it until it goes
    std::unique_ptr<dflash2::drafter> df;
    dflash2::lm_head_fn df_lm;                    // the full head (only without a draft_vocab.txt)
    std::vector<float> df_mask_emb, df_anchor_emb, df_taps;
    int df_limit = 1 << 30;          // the drafter's context is valid below this (lowered by set_context_length)
    bool df_reset_pending = false;   // the context was replaced (clear / write_state): the drafter starts over
    bool df_broken = false;          // a drafter run failed: no more speculation
    bool spec_prime_pending = false; // a prefill ran: the next cycle's extend is the prompt's (charged to prefill)
    std::vector<int> stop_tokens;
    std::function<int(int, const float*, int)> spec_chooser;
    std::vector<float> spec_logits;  // [VERIFY_ROWS][VOCAB_PAD] of the last cycle
    int spec_logit_rows = 0;
    uint64_t spec_last_prime_us = 0;
    // cost-based adaptive speculation guard: EMA of a full non-prime cycle against the same tokens decoded plainly
    static constexpr int PROBE_TOKENS = 256;
    static int probe_tokens_base();
    struct spec_guard_state {
        double ema_cycle_us = 0;   // EMA of a full non-probe cycle
        double ema_commit = 0;     // EMA of committed tokens (AL + 1) in non-probe cycles
        double ema_plain_us = 0;   // EMA of one plain decode token (measured inside forward's compute)
        double probe_cycle_us = 0; // EMA of probe cycles (bypass == true)
        double probe_commit = 0;   // EMA of committed tokens in probe cycles
        int seen = 0;              // non-probe cycles accounted in the cycle/commit EMA
        int probe_seen = 0;        // probe cycles accounted in the probe EMA
        int probe_good = 0;        // consecutive cold probes below the exit threshold
        int plain_seen = 0;        // forward() calls observed
        int plain_since_probe = 0; // plain tokens decoded since bypass began
        int probe_tokens = probe_tokens_base(); // current probe interval (256 -> 512 backoff)
        int ctx_bucket = -1;       // context-length band (0/4096/16384/24576) last seen
        bool bypass = false;       // speculation is skipped until the next probe
    } sg;
    struct spec_counters {
        uint64_t cycles = 0, accepted = 0, drafted = 0, tokens = 0, declines = 0, restarts = 0, host_verifies = 0;
        uint64_t guard_skips = 0;
        uint64_t extend_rows = 0, prime_cycles = 0, prime_rows = 0;
        uint64_t extend_us = 0, draft_us = 0, verify_us = 0, commit_us = 0, cycle_us = 0, prime_us = 0;
        uint64_t hist[VERIFY_ROWS] = {};   // cycles by drafts accepted (0 .. 7)
    } sc;

    std::unique_ptr<hybrid_engine_state> legacy_checkpoint;
    compute_thread compute;   // runs model.run(); see compute_thread

    Impl(LM_Config config, npu_xclbin_manager* npu, int MAX_L);

    /// \brief the tower's rows (bf16, [cells of all the images][D]) for the payload's images; run on the compute thread
    std::vector<uint16_t> encode_images(const inkling2_payload_t& payload);

    /// \brief logits_f32 -> logits
    buffer<bf16>& publish_logits();

    std::unique_ptr<hybrid_engine_state> new_state();
    int read_state(hybrid_engine_state& st, int kv_from);
    /// \param own st is this engine's checkpoint (restore()): the taps and the drafter's context below its length that no
    ///        step rewrote since the checkpoint are kept; any other state makes the drafter start over
    int write_state(const hybrid_engine_state& st, bool own = false);
    int write_state_kv(const hybrid_engine_state& st);
    bool state_fits(const hybrid_engine_state& st) const;
    /// \brief one decode token on the NPU (host fallback if a run fails): logits_f32
    void decode_npu(int id);
    /// \brief the batched verify on the NPU (false: not available / a run failed, nothing changed: the host verifies);
    ///        retry: the rerun after recover_npu
    bool verify_npu(const int* ids, float* logits, bool retry = false);
    /// \brief NPU output that read a weight buffer without its device mapping (inkling2_prefill::rebind_weights): a
    ///        non-finite x (rows of D, bf16), or logits (rows of ld, every stride-th checked) non-finite or more than
    ///        half pinned at -SOFTCAP (softcap's exp clamp maps NaN there)
    static bool sick_output(const uint16_t* x, int rows, const float* logits, size_t ld, int stride);
    /// \brief after sick output / a failed HRX run: release the current NPU objects, on HRX shut the HRX
    ///        runtime down and recreate a clean context, rebind the prefill weights and reload the device state
    ///        from the host. Returns true when the NPU decode is usable again.
    bool recover_npu();
    /// \brief tear down the NPU contexts (lm_head, verify, decode); recreate them cleanly when `recreate` is true
    void reset_npu_state(bool recreate);
    void make_v8();
    /// \brief verify() / rollback() on the compute thread
    void verify_block(const int* ids, float* logits);
    void rollback_block(int keep);
    /// \brief load the drafter of config's draft_model_path (FLM_DFLASH_PATH overrides, FLM_DFLASH=0 skips); a missing
    ///        or failing piece leaves df null with a warning
    void load_drafter();
    /// \brief one speculative cycle on the compute thread (see inkling2_npu::speculate)
    void speculate_cycle(int last_token, int max_draft, std::vector<int>& out);
    /// \brief the drafter's context no longer matches the sequence (it was replaced by one of length L)
    void forget_drafter_context(int L);
    std::string spec_stats_line() const;
    std::string spec_timing_block() const;
    /// \brief the device's tokens back into the host model (call before the host model is read or changed)
    void sync_host();
    /// \brief reset the guard EMAs when the context crosses a length band (4k/16k/24k)
    void check_guard_context(int pos);
    /// \brief (re)create the NPU decode for MAX_L (needs the prefill's weight buffers); INKLING2_NPU_DECODE=0, or a
    ///        context too long for its buffers, leaves decode on the host
    void make_fused();
};
