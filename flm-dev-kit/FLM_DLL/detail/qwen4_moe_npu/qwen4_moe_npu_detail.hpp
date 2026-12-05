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
#include "qwen4_moe_mtp.hpp"
#include "qwen4_moe_prefill.hpp"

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
    uint32_t magic = MAGIC;
    snapshot snap;
    std::vector<u16> rows;   // [image tokens among tokens[kv_from, length)][D] bf16
};

}  // namespace q4m

struct qwen4_moe_npu::Impl {
    LM_Config config;
    npu_xclbin_manager* npu = nullptr;
    qwen4_moe_npu* parent = nullptr;   // the vision tower reads its preprocessing parameters
    int MAX_L = 0;

    q4m::model model;
    q4m::mtp_engine mtp;   // optional native MTP (blk.40) speculative decoder (sibling mtp.q4nx)
    // the matrix products on the NPU (null: the host); prefill reads the decode's weight buffers, so it goes first
    std::unique_ptr<q4m::npu_decode> dec;
    std::unique_ptr<q4m::npu_prefill> pre;
    // the vision tower (null: a text-only package); the image rows of the whole sequence, for a host replay
    std::unique_ptr<Qwen4_MOEVLImageEncoder> vision;
    std::vector<q4m::u16> seq_rows;   // [image tokens so far][D] bf16
    std::vector<float> logits_f32;
    buffer<bf16> logits;   // vocab_size; forward() / prefill() return a view of it

    std::unique_ptr<q4m::saved_context> legacy;   // checkpoint()'s copy
    q4m::compute_thread compute;   // runs model.run(); see compute_thread

    Impl(LM_Config config, npu_xclbin_manager* npu, qwen4_moe_npu* parent, int MAX_L);
    ~Impl();

    /// \brief after the load: the decode and prefill backends from xclbins/<model>/ (Q4M_NPU_DECODE=0: decode and
    ///        prefill on the host, Q4M_NPU_PREFILL=0: prefill on the host)
    void make_backends();
    /// \brief the host takes every product from now on
    void drop_backends(const std::string& why);
    /// \brief model.run() of n tokens into logits_f32 on the compute thread. An NPU run that does not complete moves
    ///        the engine to the host, which replays the context and runs the tokens again.
    /// \param pos null (text positions) or [n][3] M-RoPE positions; rows: the image tokens' rows, appended to seq_rows;
    ///        next: the next text position after these tokens (-1: the last one's + 1)
    void run(const int* ids, int n, const int* pos = nullptr, const std::vector<q4m::u16>& rows = {}, int next = -1);
    /// \brief on the compute thread: the vision tower's rows of the payload's images and the M-RoPE positions of ids
    ///        (empty: a text prompt). Image k's grid_h * grid_w / 4 tokens sit at (t, t + row, t + col) of its merged
    ///        grid; the text after it continues at t + max(grid_h, grid_w) / 2, which `next` gets after the last id.
    void image_inputs(const std::vector<int>& ids, const qwen4_moe_image_payload_t* payload, std::vector<int>& pos,
                      std::vector<q4m::u16>& rows, int& next);

    /// \brief logits_f32 -> logits
    buffer<bf16>& publish_logits();
    /// \brief the live context into c, rows from kv_from on; returns its length
    int read_context(q4m::saved_context& c, int kv_from);
    /// \brief c back into the engine (rows_only: only the rows it holds); the rows before its kv_from must be live.
    ///        Returns its length, -1 if it does not fit.
    int write_context(const q4m::saved_context& c, bool rows_only);
};
