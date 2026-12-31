// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#include "qwen4_moe_gpu_moe.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>
#include <type_traits>
#include <utility>

#include "qwen4_moe_gpu_moe_code.hpp"
#include "qwen4_moe_iq_tables.hpp"

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

namespace q4m {

namespace {

constexpr int MOE_D = 2048;
constexpr int MOE_FF = 512;
constexpr int MOE_NE = 256;
constexpr int MOE_TOPK = 8;
constexpr int MOE_G = 8;
constexpr int MOE_SWIGLU_GROUPS = 4;
constexpr int MOE_PROJ_GROUPS = 8;
constexpr int MOE_THREADS = 256;
constexpr int NUM_IQ_FMTS = 7;  // IQ1_S .. IQ3_S

// Verified against ROCm 7.2 hip_runtime_api.h on Windows x64.
constexpr int HIP_NOT_READY = 600;
constexpr int HIP_H2D = 1;
constexpr int HIP_D2H = 2;
constexpr unsigned HIP_HOST_MAPPED = 0x2u;
constexpr unsigned HIP_STREAM_NON_BLOCKING = 0x1u;
constexpr unsigned HIP_EVENT_DISABLE_TIMING = 0x2u;
constexpr int HIP_ATTR_INTEGRATED = 16;
constexpr int HIP_ATTR_MAJOR = 23;
constexpr int HIP_ATTR_MINOR = 61;
constexpr int HIP_ATTR_MP_COUNT = 63;

constexpr double WAIT_LIMIT_US = 60e6;

double now_us() {
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

int fmt_index(vnni::MoeWeightFmt f) {
    switch (f) {
        case vnni::MoeWeightFmt::IQ1_S:   return 0;
        case vnni::MoeWeightFmt::IQ1_M:   return 1;
        case vnni::MoeWeightFmt::IQ2_XXS: return 2;
        case vnni::MoeWeightFmt::IQ2_XS:  return 3;
        case vnni::MoeWeightFmt::IQ2_S:   return 4;
        case vnni::MoeWeightFmt::IQ3_XXS: return 5;
        case vnni::MoeWeightFmt::IQ3_S:   return 6;
        default:                          return -1;
    }
}

constexpr const char* kFmtTag[NUM_IQ_FMTS] = {
    "iq1s", "iq1m", "iq2xxs", "iq2xs", "iq2s", "iq3xxs", "iq3s"
};

struct GpuEntry {
    int slot;
    int first;
    int count;
    int chunks;
    int index;
};

struct GpuIqTables {
    void* iq2xxs = nullptr;
    void* iq2xs = nullptr;
    void* iq2s = nullptr;
    void* iq3xxs = nullptr;
    void* iq3s = nullptr;
    void* iq1s = nullptr;
};

bool trace_scratch() {
    static const bool enabled = std::getenv("Q4M_GPU_MOE_SCRATCH_TRACE") != nullptr;
    return enabled;
}

void log_scratch(const char* action, gpu_moe::scratch_bytes before, gpu_moe::scratch_bytes after) {
    std::fprintf(stderr, "qwen4_moe: GPU MoE scratch %s: pinned=%zu->%zu device=%zu->%zu bytes\n",
                 action, before.pinned, after.pinned, before.device, after.device);
}

bool fake_fail() {
    static const int at = std::getenv("Q4M_FAKE_GPU_MOE_FAIL_AT") ? std::atoi(std::getenv("Q4M_FAKE_GPU_MOE_FAIL_AT")) : 0;
    static std::atomic<int> calls{0};
    return at > 0 && ++calls == at;
}

bool fake_finish_fail() {
    static const int at = std::getenv("Q4M_FAKE_GPU_MOE_FAIL_FINISH_AT") ? std::atoi(std::getenv("Q4M_FAKE_GPU_MOE_FAIL_FINISH_AT")) : 0;
    static std::atomic<int> calls{0};
    return at > 0 && ++calls == at;
}

}  // namespace

gpu_moe_policy gpu_moe_policy::for_cus(int physical_cus, int wgp_count, int arch_major, int arch_minor, bool integrated) {
    gpu_moe_policy p{};
    p.physical_cus = std::max(1, physical_cus);
    p.wgp_count = wgp_count > 0 ? wgp_count : std::max(1, p.physical_cus / (arch_major >= 10 ? 2 : 1));
    p.arch_major = arch_major;
    p.arch_minor = arch_minor;
    p.integrated = integrated;

    // Smoothly scale the CPU->GPU crossover token threshold with physical CU count.
    // Calibrated on 16-CU Radeon 890M multi-turn Agent A/B: below ~512 tokens, 40-layer weight
    // streaming (~1.8-2.0 s) outweighs production 12-core AVX-512 VNNI reading mmap in place.
    const double scaled = 512.0 * std::sqrt(16.0 / static_cast<double>(p.physical_cus));
    p.min_tokens = std::clamp(static_cast<int>(std::lround(scaled / 64.0)) * 64, 256, 1024);
    if (const char* env_min = std::getenv("Q4M_GPU_MOE_MIN_T")) {
        const int v = std::atoi(env_min);
        if (v > 0) p.min_tokens = v;
    }

    // TDR-safe dispatch slicing: keep every individual kernel launch short across 8..40+ CUs.
    p.max_wg_per_launch = std::clamp(p.physical_cus * 256, 1024, 16384);
    p.allow_dual_overlap = p.physical_cus >= 8;
    return p;
}

struct gpu_moe::hip_api {
    int (*init)(unsigned);
    int (*device_name)(char*, int, int);
    int (*device_attr)(int*, int, int);
    const char* (*error_string)(int);
    int (*module_load)(void**, const void*);
    int (*module_unload)(void*);
    int (*get_function)(void**, void*, const char*);
    int (*launch)(void*, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, void*, void**, void**);
    int (*gpu_alloc)(void**, size_t);
    int (*gpu_free)(void*);
    int (*host_alloc)(void**, size_t, unsigned);
    int (*host_free)(void*);
    int (*host_dev_ptr)(void**, void*, unsigned);
    int (*copy_async)(void*, const void*, size_t, int, void*);
    int (*stream_create_flags)(void**, unsigned);
    int (*stream_destroy)(void*);
    int (*stream_query)(void*);
    int (*event_create_flags)(void**, unsigned);
    int (*event_destroy)(void*);
    int (*event_record)(void*, void*);
    int (*event_query)(void*);

    std::string failure(int status, const char* what) const {
        const char* detail = error_string(status);
        return std::string(what) + " failed: " + (detail ? detail : "HIP error") + " (" + std::to_string(status) + ")";
    }

    std::string drain_failure(int status, const char* what) const {
        return status == HIP_NOT_READY ? std::string(what) + " timed out" : failure(status, what);
    }

    static const hip_api* get() {
#ifdef _WIN32
        static hip_api api{};
        static const bool loaded = [] {
            HMODULE dll = GetModuleHandleW(L"amdhip64_7.dll");
            if (!dll) dll = LoadLibraryExW(L"amdhip64_7.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
            if (!dll) return false;
            auto find = [dll](auto& f, const char* name) {
                f = reinterpret_cast<std::remove_reference_t<decltype(f)>>(GetProcAddress(dll, name));
                return f != nullptr;
            };
            return find(api.init, "hipInit")
                && find(api.device_name, "hipDeviceGetName")
                && find(api.device_attr, "hipDeviceGetAttribute")
                && find(api.error_string, "hipGetErrorString")
                && find(api.module_load, "hipModuleLoadData")
                && find(api.module_unload, "hipModuleUnload")
                && find(api.get_function, "hipModuleGetFunction")
                && find(api.launch, "hipModuleLaunchKernel")
                && find(api.gpu_alloc, "hipMalloc")
                && find(api.gpu_free, "hipFree")
                && find(api.host_alloc, "hipHostMalloc")
                && find(api.host_free, "hipHostFree")
                && find(api.host_dev_ptr, "hipHostGetDevicePointer")
                && find(api.copy_async, "hipMemcpyAsync")
                && find(api.stream_create_flags, "hipStreamCreateWithFlags")
                && find(api.stream_destroy, "hipStreamDestroy")
                && find(api.stream_query, "hipStreamQuery")
                && find(api.event_create_flags, "hipEventCreateWithFlags")
                && find(api.event_destroy, "hipEventDestroy")
                && find(api.event_record, "hipEventRecord")
                && find(api.event_query, "hipEventQuery");
        }();
        return loaded ? &api : nullptr;
#else
        return nullptr;
#endif
    }
};

struct gpu_moe::impl {
    struct dev_buf {
        void* ptr = nullptr;
        size_t bytes = 0;
    };
    struct mapped_buf {
        void* host = nullptr;
        void* dev = nullptr;
        size_t bytes = 0;
    };

    void* module = nullptr;
    void* stream = nullptr;
    void* ev_swiglu = nullptr;

    void* fn_quantize = nullptr;
    void* fn_add = nullptr;
    void* fn_swiglu[NUM_IQ_FMTS] = {};
    void* fn_mat512[NUM_IQ_FMTS] = {};
    void* fn_project[NUM_IQ_FMTS] = {};

    dev_buf tab_buf;
    GpuIqTables tables{};

    // 3 mapped pinned weight slots (gate, up, down): <= 330 MiB total, zero weight VRAM duplication.
    mapped_buf w_gate;
    mapped_buf w_up;
    mapped_buf w_down;

    // Pinned host staging for inputs/outputs + device activation scratch.
    mapped_buf h_x;
    mapped_buf h_out;
    mapped_buf h_entries;
    mapped_buf h_members;
    mapped_buf h_coef;

    dev_buf d_x;
    dev_buf d_q;
    dev_buf d_s;
    dev_buf d_hidden;
    dev_buf d_hq;
    dev_buf d_hs;
    dev_buf d_part;
    dev_buf d_out;
    dev_buf d_entries;
    dev_buf d_members;
    dev_buf d_coef;

    scratch_bytes scratch;
    bool stream_unconfirmed = false;

    // An unsuccessful submission can leave earlier operations queued. Only a
    // successful query makes the stream's buffers safe to reuse or free.
    int drain_stream(const hip_api& hip) {
        const double deadline = now_us() + WAIT_LIMIT_US;
        for (;;) {
            const int status = hip.stream_query(stream);
            if (status == 0) stream_unconfirmed = false;
            if (status != HIP_NOT_READY || now_us() > deadline) return status;
            std::this_thread::yield();
        }
    }

    int release(const hip_api& hip, dev_buf& b) {
        if (!b.ptr) return 0;
        const int status = hip.gpu_free(b.ptr);
        if (status == 0) {
            scratch.device -= b.bytes;
            b = {};
        }
        return status;
    }

    int release(const hip_api& hip, mapped_buf& b) {
        if (!b.host) return 0;
        const int status = hip.host_free(b.host);
        if (status == 0) {
            scratch.pinned -= b.bytes;
            b = {};
        }
        return status;
    }

    // Dedicated background submission thread so start() returns immediately for NPU overlap.
    struct job_state {
        vnni::LayerHostMoe exps{};
        int T = 0;
        int n_active = 0;
        int n_entries = 0;
        int active_eids[MOE_NE] = {};
        double pack_us = 0.0;
        double gpu_us = 0.0;
        bool ok = false;
        std::string err;
    };
    std::mutex mu;
    std::condition_variable cv_go;
    std::condition_variable cv_done;
    bool stop = false;
    bool has_job = false;
    bool finish_pending = false;  // caller owns the result until finish() or trim()
    job_state job{};
    std::thread worker;

    void wait_for_worker() {
        std::unique_lock<std::mutex> lk(mu);
        cv_done.wait(lk, [&] { return !has_job; });
    }

    // Dedicated second copy thread so gate & up copy in parallel without touching q4m::pool().
    std::mutex cp_mu;
    std::condition_variable cp_go;
    std::condition_variable cp_done;
    bool cp_stop = false;
    bool cp_busy = false;
    void* cp_dst = nullptr;
    const uint8_t* cp_src = nullptr;
    size_t cp_exp_bytes = 0;
    const int* cp_eids = nullptr;
    int cp_n_active = 0;
    std::thread cp_worker;
};

gpu_moe::gpu_moe() : p_(std::make_unique<impl>()) {}

bool gpu_moe::supports(const vnni::LayerHostMoe& exps) {
    return exps.valid()
        && fmt_index(exps.gate_fmt) >= 0
        && fmt_index(exps.up_fmt) >= 0
        && fmt_index(exps.down_fmt) >= 0;
}

bool gpu_moe::worthwhile(int T) const {
    return !disabled_ && T >= policy_.min_tokens;
}

gpu_moe::scratch_bytes gpu_moe::scratch_usage() const {
    return p_->scratch;
}

std::unique_ptr<gpu_moe> gpu_moe::create(std::string& why) {
    std::unique_ptr<gpu_moe> g(new gpu_moe());
    g->hip = hip_api::get();
    if (!g->hip) {
        why = "no HIP 7 runtime (amdhip64_7.dll)";
        return nullptr;
    }
    const hip_api& hip = *g->hip;
    auto check = [&](int st, const char* what) -> bool {
        if (st == 0) return true;
        why = hip.failure(st, what);
        return false;
    };
    char name[256] = {};
    int mp = 0, maj = 0, min = 0, integ = 0;
    if (!check(hip.init(0), "hipInit")
        || !check(hip.device_name(name, sizeof(name), 0), "hipDeviceGetName")
        || !check(hip.device_attr(&mp, HIP_ATTR_MP_COUNT, 0), "hipDeviceGetAttribute(MP)")
        || !check(hip.device_attr(&maj, HIP_ATTR_MAJOR, 0), "hipDeviceGetAttribute(Major)")
        || !check(hip.device_attr(&min, HIP_ATTR_MINOR, 0), "hipDeviceGetAttribute(Minor)")) {
        return nullptr;
    }
    (void)hip.device_attr(&integ, HIP_ATTR_INTEGRATED, 0);
    if (maj != 11) {
        why = "GPU IQ-MoE kernel is compiled for gfx11-generic (found arch " + std::to_string(maj) + "." + std::to_string(min) + ")";
        return nullptr;
    }
    const int physical_cus = (maj >= 10) ? mp * 2 : mp;
    g->policy_ = gpu_moe_policy::for_cus(physical_cus, mp, maj, min, integ != 0);
    g->device_ = name;

    impl& P = *g->p_;
    if (!check(hip.module_load(&P.module, qwen4_moe_gpu_moe_code), "hipModuleLoadData(gpu_moe)")
        || !check(hip.stream_create_flags(&P.stream, HIP_STREAM_NON_BLOCKING), "hipStreamCreateWithFlags")
        || !check(hip.event_create_flags(&P.ev_swiglu, HIP_EVENT_DISABLE_TIMING), "hipEventCreateWithFlags")
        || !check(hip.get_function(&P.fn_quantize, P.module, "q4m_quantize_q8"), "get q4m_quantize_q8")
        || !check(hip.get_function(&P.fn_add, P.module, "q4m_add_routes"), "get q4m_add_routes")) {
        return nullptr;
    }
    for (int f = 0; f < NUM_IQ_FMTS; ++f) {
        const std::string s1 = std::string("q4m_swiglu_") + kFmtTag[f];
        const std::string s2 = std::string("q4m_mat512_") + kFmtTag[f];
        const std::string s3 = std::string("q4m_project_") + kFmtTag[f];
        if (!check(hip.get_function(&P.fn_swiglu[f], P.module, s1.c_str()), s1.c_str())
            || !check(hip.get_function(&P.fn_mat512[f], P.module, s2.c_str()), s2.c_str())
            || !check(hip.get_function(&P.fn_project[f], P.module, s3.c_str()), s3.c_str())) {
            return nullptr;
        }
    }

    // Upload all 6 ggml codebook tables once into a single contiguous RO device buffer (~34 KiB).
    auto align64 = [](size_t n) { return (n + 63u) & ~size_t(63); };
    const size_t off_2xxs = 0;
    const size_t off_2xs  = align64(off_2xxs + sizeof(vnni::iq2xxs_grid));
    const size_t off_2s   = align64(off_2xs  + sizeof(vnni::iq2xs_grid));
    const size_t off_3xxs = align64(off_2s   + sizeof(vnni::iq2s_grid));
    const size_t off_3s   = align64(off_3xxs + sizeof(vnni::iq3xxs_grid));
    const size_t off_1s   = align64(off_3s   + sizeof(vnni::iq3s_grid));
    const size_t tab_total = align64(off_1s  + sizeof(vnni::iq1s_grid_p1));
    auto host_tab = std::make_unique<uint8_t[]>(tab_total);
    std::memcpy(host_tab.get() + off_2xxs, vnni::iq2xxs_grid,  sizeof(vnni::iq2xxs_grid));
    std::memcpy(host_tab.get() + off_2xs,  vnni::iq2xs_grid,   sizeof(vnni::iq2xs_grid));
    std::memcpy(host_tab.get() + off_2s,   vnni::iq2s_grid,    sizeof(vnni::iq2s_grid));
    std::memcpy(host_tab.get() + off_3xxs, vnni::iq3xxs_grid,  sizeof(vnni::iq3xxs_grid));
    std::memcpy(host_tab.get() + off_3s,   vnni::iq3s_grid,    sizeof(vnni::iq3s_grid));
    std::memcpy(host_tab.get() + off_1s,   vnni::iq1s_grid_p1, sizeof(vnni::iq1s_grid_p1));

    if (!check(hip.gpu_alloc(&P.tab_buf.ptr, tab_total), "hipMalloc(iq_tables)")) return nullptr;
    P.tab_buf.bytes = tab_total;
    P.stream_unconfirmed = true;
    const int uploaded = hip.copy_async(P.tab_buf.ptr, host_tab.get(), tab_total, HIP_H2D, P.stream);
    const int drained = P.drain_stream(hip);
    if (drained != 0) {
        // HIP might still read this upload source; retain it along with the device resources.
        (void)host_tab.release();
    }
    if (!check(uploaded, "upload(iq_tables)")) {
        if (drained != 0) why += "; " + hip.drain_failure(drained, "IQ table upload stream");
        return nullptr;
    }
    if (drained != 0) {
        why = hip.drain_failure(drained, "IQ table upload stream");
        return nullptr;
    }

    auto* base = static_cast<uint8_t*>(P.tab_buf.ptr);
    P.tables.iq2xxs = base + off_2xxs;
    P.tables.iq2xs  = base + off_2xs;
    P.tables.iq2s   = base + off_2s;
    P.tables.iq3xxs = base + off_3xxs;
    P.tables.iq3s   = base + off_3s;
    P.tables.iq1s   = base + off_1s;

    // Start dedicated helper copy thread + submission worker thread with above-normal priority
    // so Windows pinned CPU pool threads never starve GPU weight staging or kernel dispatch.
    gpu_moe* self = g.get();
    P.cp_worker = std::thread([self] {
#ifdef _WIN32
        SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL);
#endif
        impl& I = *self->p_;
        for (;;) {
            {
                std::unique_lock<std::mutex> lk(I.cp_mu);
                I.cp_go.wait(lk, [&] { return I.cp_stop || I.cp_busy; });
                if (I.cp_stop) break;
            }
            if (I.cp_n_active == MOE_NE) {
                std::memcpy(I.cp_dst, I.cp_src, static_cast<size_t>(MOE_NE) * I.cp_exp_bytes);
            } else {
                auto* out = static_cast<uint8_t*>(I.cp_dst);
                for (int s = 0; s < I.cp_n_active; ++s) {
                    std::memcpy(out + static_cast<size_t>(s) * I.cp_exp_bytes,
                                I.cp_src + static_cast<size_t>(I.cp_eids[s]) * I.cp_exp_bytes, I.cp_exp_bytes);
                }
            }
            {
                std::lock_guard<std::mutex> lk(I.cp_mu);
                I.cp_busy = false;
            }
            I.cp_done.notify_one();
        }
    });
    P.worker = std::thread([self] {
#ifdef _WIN32
        SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL);
#endif
        impl& I = *self->p_;
        const hip_api& H = *self->hip;
        auto ok = [&](int s, const char* w, std::string& err) -> bool {
            if (s == 0) return true;
            err = H.failure(s, w);
            return false;
        };
        auto pack_experts = [](void* dst, const uint8_t* src, size_t exp_bytes, const int* eids, int n_active) {
            if (n_active == MOE_NE) {
                std::memcpy(dst, src, static_cast<size_t>(MOE_NE) * exp_bytes);
                return;
            }
            auto* out = static_cast<uint8_t*>(dst);
            for (int s = 0; s < n_active; ++s) {
                std::memcpy(out + static_cast<size_t>(s) * exp_bytes,
                            src + static_cast<size_t>(eids[s]) * exp_bytes, exp_bytes);
            }
        };
        auto launch_batched = [&](void* fn, int total_wg, int& wg0, void** args, std::string& err) -> bool {
            const int batch = self->policy_.max_wg_per_launch;
            for (wg0 = 0; wg0 < total_wg;) {
                const int n = std::min(batch, total_wg - wg0);
                if (!ok(H.launch(fn, static_cast<unsigned>(n), 1, 1, MOE_THREADS, 1, 1, 0, I.stream, args, nullptr),
                        "hipModuleLaunchKernel", err)) {
                    return false;
                }
                wg0 += n;
            }
            return true;
        };

        for (;;) {
            {
                std::unique_lock<std::mutex> lk(I.mu);
                I.cv_go.wait(lk, [&] { return I.stop || I.has_job; });
                if (I.stop) break;
            }
            auto& J = I.job;
            J.ok = false;
            J.err.clear();
            J.pack_us = 0.0;
            J.gpu_us = 0.0;
            const double t_start = now_us();

            const int T = J.T;
            const int pairs = T * MOE_TOPK;
            const int gf = fmt_index(J.exps.gate_fmt);
            const int uf = fmt_index(J.exps.up_fmt);
            const int df = fmt_index(J.exps.down_fmt);

            // 1. Copy active gate + up experts in parallel from mmap into mapped-pinned host buffers.
            const double tp0 = now_us();
            {
                std::lock_guard<std::mutex> clk(I.cp_mu);
                I.cp_dst = I.w_up.host;
                I.cp_src = J.exps.up_raw;
                I.cp_exp_bytes = J.exps.up_exp_bytes;
                I.cp_eids = J.active_eids;
                I.cp_n_active = J.n_active;
                I.cp_busy = true;
            }
            I.cp_go.notify_one();
            pack_experts(I.w_gate.host, J.exps.gate_raw, J.exps.gate_exp_bytes, J.active_eids, J.n_active);
            {
                std::unique_lock<std::mutex> clk(I.cp_mu);
                I.cp_done.wait(clk, [&] { return !I.cp_busy; });
            }
            J.pack_us += now_us() - tp0;

            // 2. Upload activations/routing & launch quantize(X) + SwiGLU(gate, up).
            I.stream_unconfirmed = true;
            bool good = ok(H.copy_async(I.d_x.ptr, I.h_x.host, static_cast<size_t>(T) * MOE_D * sizeof(float), HIP_H2D, I.stream), "copy x", J.err)
                     && ok(H.copy_async(I.d_entries.ptr, I.h_entries.host, static_cast<size_t>(J.n_entries) * sizeof(GpuEntry), HIP_H2D, I.stream), "copy entries", J.err)
                     && ok(H.copy_async(I.d_members.ptr, I.h_members.host, static_cast<size_t>(pairs) * sizeof(int), HIP_H2D, I.stream), "copy members", J.err)
                     && ok(H.copy_async(I.d_coef.ptr, I.h_coef.host, static_cast<size_t>(pairs) * sizeof(float), HIP_H2D, I.stream), "copy coef", J.err);

            if (good) {
                size_t x_groups = static_cast<size_t>(T) * (MOE_D / 32);
                void* q_args[] = {&I.d_x.ptr, &I.d_q.ptr, &I.d_s.ptr, &x_groups};
                const unsigned q_grid = static_cast<unsigned>((x_groups + 7) / 8);
                good = ok(H.launch(I.fn_quantize, q_grid, 1, 1, MOE_THREADS, 1, 1, 0, I.stream, q_args, nullptr), "quantize x", J.err);
            }
            if (good) {
                int wg0 = 0;
                const int sw_wg = J.n_entries * MOE_SWIGLU_GROUPS;
                GpuIqTables tb = I.tables;
                if (gf == uf) {
                    size_t stride = J.exps.gate_exp_bytes;
                    void* sw_args[] = {&I.d_entries.ptr, &I.d_members.ptr, &I.w_gate.dev, &I.w_up.dev,
                                       &stride, &tb, &I.d_q.ptr, &I.d_s.ptr, &I.d_hidden.ptr, &wg0};
                    good = launch_batched(I.fn_swiglu[gf], sw_wg, wg0, sw_args, J.err);
                } else {
                    size_t g_stride = J.exps.gate_exp_bytes;
                    size_t u_stride = J.exps.up_exp_bytes;
                    int mode0 = 0, mode1 = 1;
                    void* g_args[] = {&I.d_entries.ptr, &I.d_members.ptr, &I.w_gate.dev, &g_stride,
                                      &tb, &I.d_q.ptr, &I.d_s.ptr, &I.d_hidden.ptr, &mode0, &wg0};
                    void* u_args[] = {&I.d_entries.ptr, &I.d_members.ptr, &I.w_up.dev, &u_stride,
                                      &tb, &I.d_q.ptr, &I.d_s.ptr, &I.d_hidden.ptr, &mode1, &wg0};
                    good = launch_batched(I.fn_mat512[gf], sw_wg, wg0, g_args, J.err)
                        && launch_batched(I.fn_mat512[uf], sw_wg, wg0, u_args, J.err);
                }
            }
            if (good) {
                // Flush swiglu submission immediately so the GPU starts computing while CPU packs down!
                const int qs = H.stream_query(I.stream);
                if (qs != 0 && qs != HIP_NOT_READY) good = ok(qs, "flush swiglu", J.err);
            }

            // 3. While GPU runs SwiGLU (~20 ms), CPU packs active `down` experts (~3-5 ms) into w_down!
            if (good) {
                const double tp1 = now_us();
                pack_experts(I.w_down.host, J.exps.down_raw, J.exps.dn_exp_bytes, J.active_eids, J.n_active);
                J.pack_us += now_us() - tp1;
            }

            // 4. Launch quantize(hidden) + project(down) + add_routes + D2H copy.
            if (good) {
                size_t h_groups = static_cast<size_t>(pairs) * (MOE_FF / 32);
                void* qh_args[] = {&I.d_hidden.ptr, &I.d_hq.ptr, &I.d_hs.ptr, &h_groups};
                const unsigned qh_grid = static_cast<unsigned>((h_groups + 7) / 8);
                good = ok(H.launch(I.fn_quantize, qh_grid, 1, 1, MOE_THREADS, 1, 1, 0, I.stream, qh_args, nullptr), "quantize hidden", J.err);
            }
            if (good) {
                int wg0 = 0;
                const int pr_wg = J.n_entries * MOE_PROJ_GROUPS;
                size_t d_stride = J.exps.dn_exp_bytes;
                GpuIqTables tb = I.tables;
                void* pr_args[] = {&I.d_entries.ptr, &I.d_members.ptr, &I.w_down.dev, &d_stride,
                                   &tb, &I.d_hq.ptr, &I.d_hs.ptr, &I.d_coef.ptr, &I.d_part.ptr, &wg0};
                good = launch_batched(I.fn_project[df], pr_wg, wg0, pr_args, J.err);
            }
            if (good) {
                int tokens = T;
                void* add_args[] = {&I.d_part.ptr, &I.d_out.ptr, &tokens};
                const unsigned add_grid = static_cast<unsigned>((static_cast<size_t>(T) * MOE_D + MOE_THREADS - 1) / MOE_THREADS);
                good = ok(H.launch(I.fn_add, add_grid, 1, 1, MOE_THREADS, 1, 1, 0, I.stream, add_args, nullptr), "add_routes", J.err)
                    && ok(H.copy_async(I.h_out.host, I.d_out.ptr, static_cast<size_t>(T) * MOE_D * sizeof(float), HIP_D2H, I.stream), "copy out", J.err);
            }
            const int drained = I.drain_stream(H);
            if (drained != 0) {
                if (!J.err.empty()) J.err += "; ";
                J.err += H.drain_failure(drained, "GPU MoE stream");
            }

            J.gpu_us = now_us() - t_start;
            J.ok = good && drained == 0;
            {
                std::lock_guard<std::mutex> lk(I.mu);
                I.has_job = false;
            }
            I.cv_done.notify_one();
        }
    });

    return g;
}

gpu_moe::~gpu_moe() {
    if (p_) {
        impl& P = *p_;
        // Let a queued job drain before stopping either worker.
        trim();
        if (P.worker.joinable()) {
            {
                std::lock_guard<std::mutex> lk(P.mu);
                P.stop = true;
            }
            P.cv_go.notify_one();
            P.worker.join();
        }
        if (P.cp_worker.joinable()) {
            {
                std::lock_guard<std::mutex> lk(P.cp_mu);
                P.cp_stop = true;
            }
            P.cp_go.notify_one();
            P.cp_worker.join();
        }
        if (hip && !P.stream_unconfirmed) {
            if (P.tab_buf.ptr) hip->gpu_free(P.tab_buf.ptr);
            if (P.ev_swiglu) hip->event_destroy(P.ev_swiglu);
            if (P.stream) hip->stream_destroy(P.stream);
            if (P.module) hip->module_unload(P.module);
        }
    }
}

void gpu_moe::trim() {
    if (!p_ || !hip) return;
    impl& P = *p_;
    P.wait_for_worker();
    if (std::exchange(P.finish_pending, false) && !P.job.ok) {
        error_.swap(P.job.err);
        disabled_ = true;
    }
    const auto before = P.scratch;
    if (before == scratch_bytes{}) return;
    if (P.stream_unconfirmed) {
        if (trace_scratch()) log_scratch("retained (stream completion unconfirmed)", before, before);
        return;
    }
    for (auto* b : {&P.d_x, &P.d_q, &P.d_s, &P.d_hidden, &P.d_hq, &P.d_hs, &P.d_part, &P.d_out,
                    &P.d_entries, &P.d_members, &P.d_coef}) {
        P.release(*hip, *b);
    }
    for (auto* b : {&P.w_gate, &P.w_up, &P.w_down, &P.h_x, &P.h_out, &P.h_entries, &P.h_members, &P.h_coef}) {
        P.release(*hip, *b);
    }
    if (trace_scratch()) log_scratch("trim", before, P.scratch);
}

bool gpu_moe::start(const float* X, const int* topk_ids, const float* topk_weights,
                    const vnni::LayerHostMoe& exps, int T) {
    if (disabled_) return false;
    impl& P = *p_;
    if (P.finish_pending) {
        error_ = "previous GPU MoE job must be finished or trimmed";
        return false;
    }
    if (fake_fail()) {
        error_ = "Q4M_FAKE_GPU_MOE_FAIL_AT";
        disabled_ = true;
        return false;
    }
    if (!X || !topk_ids || !topk_weights || T <= 0 || !supports(exps)) {
        error_ = "invalid GPU MoE inputs or unsupported weight format";
        return false;
    }

    auto ok = [&](int st, const char* what) -> bool {
        if (st == 0) return true;
        error_ = hip->failure(st, what);
        return false;
    };
    auto reserve_dev = [&](impl::dev_buf& b, size_t bytes) -> bool {
        if (bytes <= b.bytes) return true;
        void* ptr = nullptr;
        if (!ok(P.release(*hip, b), "hipFree") || !ok(hip->gpu_alloc(&ptr, bytes), "hipMalloc")) return false;
        b = {ptr, bytes};
        P.scratch.device += bytes;
        return true;
    };
    auto reserve_map = [&](impl::mapped_buf& b, size_t bytes) -> bool {
        if (b.dev && bytes <= b.bytes) return true;
        void* host = nullptr;
        if (!ok(P.release(*hip, b), "hipHostFree") || !ok(hip->host_alloc(&host, bytes, HIP_HOST_MAPPED), "hipHostMalloc")) return false;
        b = {host, nullptr, bytes};
        P.scratch.pinned += bytes;
        void* dev = nullptr;
        if (!ok(hip->host_dev_ptr(&dev, host, 0), "hipHostGetDevicePointer")) {
            P.release(*hip, b);
            return false;
        }
        b.dev = dev;
        return true;
    };

    const int pairs = T * MOE_TOPK;
    // Build compact CSR route table over only the active experts in this chunk.
    int counts[MOE_NE] = {};
    for (int i = 0; i < pairs; ++i) {
        const int e = topk_ids[i];
        if (e < 0 || e >= MOE_NE) { error_ = "expert id out of range"; return false; }
        ++counts[e];
    }
    int n_active = 0;
    int first_of[MOE_NE] = {};
    int fill_of[MOE_NE] = {};
    int slot_of[MOE_NE] = {};
    int n_entries = 0;
    int cursor = 0;
    for (int e = 0; e < MOE_NE; ++e) {
        if (counts[e] == 0) { slot_of[e] = -1; continue; }
        slot_of[e] = n_active;
        P.job.active_eids[n_active++] = e;
        first_of[e] = fill_of[e] = cursor;
        cursor += counts[e];
        n_entries += (counts[e] + MOE_G - 1) / MOE_G;
    }

    // Reserve mapped-pinned weight slots sized to the max single-layer matrix (<= 110 MiB each).
    const size_t g_bytes = static_cast<size_t>(n_active) * exps.gate_exp_bytes;
    const size_t u_bytes = static_cast<size_t>(n_active) * exps.up_exp_bytes;
    const size_t d_bytes = static_cast<size_t>(n_active) * exps.dn_exp_bytes;
    const size_t x_bytes = static_cast<size_t>(T) * MOE_D * sizeof(float);
    const size_t ent_bytes = static_cast<size_t>(n_entries) * sizeof(GpuEntry);
    const size_t mem_bytes = static_cast<size_t>(pairs) * sizeof(int);
    const size_t coef_bytes = static_cast<size_t>(pairs) * sizeof(float);

    const auto before = P.scratch;
    const bool reserved = reserve_map(P.w_gate, g_bytes)
        && reserve_map(P.w_up, u_bytes)
        && reserve_map(P.w_down, d_bytes)
        && reserve_map(P.h_x, x_bytes)
        && reserve_map(P.h_out, x_bytes)
        && reserve_map(P.h_entries, ent_bytes)
        && reserve_map(P.h_members, mem_bytes)
        && reserve_map(P.h_coef, coef_bytes)
        && reserve_dev(P.d_x, x_bytes)
        && reserve_dev(P.d_q, static_cast<size_t>(T) * MOE_D)
        && reserve_dev(P.d_s, static_cast<size_t>(T) * (MOE_D / 32) * sizeof(float))
        && reserve_dev(P.d_hidden, static_cast<size_t>(pairs) * MOE_FF * sizeof(float))
        && reserve_dev(P.d_hq, static_cast<size_t>(pairs) * MOE_FF)
        && reserve_dev(P.d_hs, static_cast<size_t>(pairs) * (MOE_FF / 32) * sizeof(float))
        && reserve_dev(P.d_part, static_cast<size_t>(pairs) * MOE_D * sizeof(float))
        && reserve_dev(P.d_out, x_bytes)
        && reserve_dev(P.d_entries, ent_bytes)
        && reserve_dev(P.d_members, mem_bytes)
        && reserve_dev(P.d_coef, coef_bytes);
    if (before != P.scratch && trace_scratch()) log_scratch("reserve", before, P.scratch);
    if (!reserved) return false;

    const double t0 = now_us();
    std::memcpy(P.h_x.host, X, x_bytes);
    std::memcpy(P.h_coef.host, topk_weights, coef_bytes);
    auto* members = static_cast<int*>(P.h_members.host);
    for (int route = 0; route < pairs; ++route) {
        const int e = topk_ids[route];
        members[fill_of[e]++] = route;
    }
    auto* entries = static_cast<GpuEntry*>(P.h_entries.host);
    int ei = 0;
    for (int s = 0; s < n_active; ++s) {
        const int e = P.job.active_eids[s];
        const int cnt = counts[e];
        const int chunks = (cnt + MOE_G - 1) / MOE_G;
        for (int c = 0; c < chunks; ++c) {
            entries[ei++] = {s, first_of[e], cnt, chunks, c};
        }
    }
    pack_us += now_us() - t0;

    P.job.exps = exps;
    P.job.T = T;
    P.job.n_active = n_active;
    P.job.n_entries = n_entries;
    P.finish_pending = true;
    {
        std::lock_guard<std::mutex> lk(P.mu);
        P.has_job = true;
    }
    P.cv_go.notify_one();
    return true;
}

bool gpu_moe::finish(float* out) {
    if (disabled_) return false;
    if (!out) { error_ = "missing GPU MoE output buffer"; return false; }
    impl& P = *p_;
    if (!P.finish_pending) { error_ = "no pending GPU MoE job"; return false; }
    const double t0 = now_us();
    P.wait_for_worker();
    wait_us += now_us() - t0;
    P.finish_pending = false;
    if (!P.job.ok) {
        error_.swap(P.job.err);
        disabled_ = true;
        return false;
    }
    // Inject only after a successful stream drain, before exposing the output to the caller.
    if (fake_finish_fail()) {
        error_ = "Q4M_FAKE_GPU_MOE_FAIL_FINISH_AT";
        disabled_ = true;
        return false;
    }
    const double tc = now_us();
    std::memcpy(out, P.h_out.host, static_cast<size_t>(P.job.T) * MOE_D * sizeof(float));
    pack_us += (now_us() - tc) + P.job.pack_us;
    gpu_us += P.job.gpu_us;
    ++layers_run;
    return true;
}

bool gpu_moe::eval(float* out, const float* X, const int* topk_ids, const float* topk_weights,
                   const vnni::LayerHostMoe& exps, int T) {
    return start(X, topk_ids, topk_weights, exps, T) && finish(out);
}

}  // namespace q4m
