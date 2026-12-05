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

}  // namespace q4m

struct qwen4_moe_npu::Impl {
    LM_Config config;
    npu_xclbin_manager* npu = nullptr;
    int MAX_L = 0;

    q4m::model model;
    // the matrix products on the NPU (null: the host); prefill reads the decode's weight buffers, so it goes first
    std::unique_ptr<q4m::npu_decode> dec;
    std::unique_ptr<q4m::npu_prefill> pre;
    std::vector<float> logits_f32;
    buffer<bf16> logits;   // vocab_size; forward() / prefill() return a view of it

    q4m::compute_thread compute;   // runs model.run(); see compute_thread

    Impl(LM_Config config, npu_xclbin_manager* npu, int MAX_L);
    ~Impl();

    /// \brief after the load: the decode and prefill backends from xclbins/<model>/ (Q4M_NPU_DECODE=0: decode and
    ///        prefill on the host, Q4M_NPU_PREFILL=0: prefill on the host)
    void make_backends();
    /// \brief the host takes every product from now on
    void drop_backends(const std::string& why);
    /// \brief model.run() of n tokens into logits_f32 on the compute thread. An NPU run that does not complete moves
    ///        the engine to the host, which replays the context and runs the tokens again.
    void run(const int* ids, int n);

    /// \brief logits_f32 -> logits
    buffer<bf16>& publish_logits();
};
