// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#include "minicpm5_moe_gpu_attention.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <thread>
#include "minicpm5_moe_gpu_attention_code.hpp"
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

using minicpm5_moe_cpu::copy_rows;
using minicpm5_moe_cpu::kv_cache_view;

namespace {
// of a workgroup, as in the .hip file
constexpr int HEADS = 4, ROWS = 32;   // the q heads and the q rows of each
constexpr int KEYS = 32;              // of one of its steps
constexpr int THREADS = 256;
// The model shape the .hip file is written for, not taken from minicpm5_moe_desc: its constants follow the
// NPU's kernels, and a change there does not change the compiled GPU kernel.
constexpr uint32_t HEAD_DIM = 128, Q_PER_KV = 16;
constexpr int HIP_NOT_READY = 600, HOST_TO_GPU = 1;   // hipErrorNotReady, hipMemcpyHostToDevice

double now_us() {
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

int round_up(int n, int m) { return (n + m - 1) / m * m; }

/// MC5_FAKE_GPU_FAIL_AT=k: the k-th call of start() or finish(), counted together, reports a
/// failure, to test the fallback
bool fake_fail() {
    static const int at = std::getenv("MC5_FAKE_GPU_FAIL_AT") ? std::atoi(std::getenv("MC5_FAKE_GPU_FAIL_AT")) : 0;
    static std::atomic<int> calls{0};
    return at > 0 && ++calls == at;
}
}  // namespace

/// \brief the HIP calls used here, with the signatures of hip_runtime_api.h (HIP 7)
struct minicpm5_moe_gpu_attention::hip_api {
    int (*init)(unsigned);
    int (*device_name)(char*, int, int);
    const char* (*error_string)(int);
    int (*module_load)(void**, const void*);
    int (*module_unload)(void*);
    int (*get_function)(void**, void*, const char*);
    int (*launch)(void*, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, void*, void**, void**);
    int (*gpu_alloc)(void**, size_t);
    int (*gpu_free)(void*);
    int (*host_alloc)(void**, size_t, unsigned);
    int (*host_free)(void*);
    int (*copy_async)(void*, const void*, size_t, int, void*);
    int (*stream_create)(void**);
    int (*stream_destroy)(void*);
    int (*stream_query)(void*);

    /// \brief the process's HIP runtime, nullptr if there is none; it stays loaded
    static const hip_api* get() {
#ifdef _WIN32
        static hip_api api;
        static const bool loaded = [] {
            // a GPU model may have loaded its own copy already: two runtimes in a process would not
            // know each other's GPU work
            HMODULE dll = GetModuleHandleW(L"amdhip64_7.dll");
            if (!dll) dll = LoadLibraryExW(L"amdhip64_7.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
            if (!dll) return false;
            auto find = [dll](auto& f, const char* name) {
                f = reinterpret_cast<std::remove_reference_t<decltype(f)>>(GetProcAddress(dll, name));
                return f != nullptr;
            };
            return find(api.init, "hipInit")
                && find(api.device_name, "hipDeviceGetName") && find(api.error_string, "hipGetErrorString")
                && find(api.module_load, "hipModuleLoadData") && find(api.module_unload, "hipModuleUnload")
                && find(api.get_function, "hipModuleGetFunction") && find(api.launch, "hipModuleLaunchKernel")
                && find(api.gpu_alloc, "hipMalloc") && find(api.gpu_free, "hipFree")
                && find(api.host_alloc, "hipHostMalloc") && find(api.host_free, "hipHostFree")
                && find(api.copy_async, "hipMemcpyAsync") && find(api.stream_create, "hipStreamCreate")
                && find(api.stream_destroy, "hipStreamDestroy") && find(api.stream_query, "hipStreamQuery");
        }();
        return loaded ? &api : nullptr;
#else
        return nullptr;
#endif
    }
};

bool minicpm5_moe_gpu_attention::_ok(int status, const char* what) {
    if (status == 0) return true;
    _error = std::string(what) + " failed: " + hip->error_string(status) + " (" + std::to_string(status) + ")";
    return false;
}

std::unique_ptr<minicpm5_moe_gpu_attention> minicpm5_moe_gpu_attention::create(const minicpm5_moe_desc& desc, std::string& why) {
    if (desc.DH != HEAD_DIM || desc.num_heads != Q_PER_KV * minicpm5_moe_desc::MODEL_KV_HEADS) {
        why = "its kernel is built for a head size of " + std::to_string(HEAD_DIM) + " and " + std::to_string(Q_PER_KV)
            + " heads per KV head, the model has " + std::to_string(desc.DH) + " and " + std::to_string(desc.num_heads)
            + " heads on " + std::to_string(minicpm5_moe_desc::MODEL_KV_HEADS) + " KV heads";
        return nullptr;
    }
    std::unique_ptr<minicpm5_moe_gpu_attention> gpu(new minicpm5_moe_gpu_attention(desc));
    gpu->hip = hip_api::get();
    if (!gpu->hip) {
        why = "no HIP 7 runtime (amdhip64_7.dll comes with the Radeon driver for Windows)";
        return nullptr;
    }
    const hip_api& hip = *gpu->hip;
    char name[256] = "";
    const bool ok = gpu->_ok(hip.init(0), "hipInit")
        && gpu->_ok(hip.device_name(name, sizeof(name), 0), "hipDeviceGetName")
        && gpu->_ok(hip.module_load(&gpu->module, minicpm5_moe_gpu_attention_code), "loading the kernel")
        && gpu->_ok(hip.get_function(&gpu->kernel, gpu->module, "minicpm5_moe_attention"), "finding the kernel")
        && gpu->_ok(hip.stream_create(&gpu->stream), "hipStreamCreate");
    if (!ok) {
        why = gpu->_error;
        return nullptr;
    }
    gpu->_device = name;
    return gpu;
}

minicpm5_moe_gpu_attention::~minicpm5_moe_gpu_attention() {
    trim();
    if (stuck) return;   // it may still use the kernel and the arrays: they stay until the process ends
    if (stream) hip->stream_destroy(stream);
    if (module) hip->module_unload(module);
}

void minicpm5_moe_gpu_attention::trim() {
    _drain();
    if (stuck) return;
    for (array* a : {&q_buf, &k_buf, &v_buf, &o_buf}) _release(*a);
}

void minicpm5_moe_gpu_attention::_release(array& a) {
    if (a.host) hip->host_free(a.host);
    if (a.gpu) hip->gpu_free(a.gpu);
    a = array();
}

bool minicpm5_moe_gpu_attention::_reserve(array& a, size_t elems, bool on_gpu) {
    if (elems <= a.elems) return true;
    _release(a);
    if (!_ok(hip->host_alloc((void**)&a.host, elems * sizeof(bf16), 0), "hipHostMalloc")
        || (on_gpu && !_ok(hip->gpu_alloc((void**)&a.gpu, elems * sizeof(bf16)), "hipMalloc"))) {
        _release(a);
        return false;
    }
    a.elems = elems;
    return true;
}

bool minicpm5_moe_gpu_attention::_drain() {
    if (stuck) return false;
    if (!in_flight) return true;
    // No sleep: on Windows the shortest one takes up to 15 ms, and a layer's attention tens of ms.
    const double give_up = now_us() + WAIT_S * 1e6;
    int status;
    while ((status = hip->stream_query(stream)) == HIP_NOT_READY) {
        if (now_us() > give_up) {
            _error = "the GPU did not finish within " + std::to_string((int)WAIT_S) + " s";
            stuck = true;
            return false;
        }
        std::this_thread::yield();
    }
    in_flight = false;
    return _ok(status, "the attention kernel");
}

bool minicpm5_moe_gpu_attention::start(const bf16* q, int q_stride, const kv_cache_view& kv, int L, int pos0, int head_begin) {
    if (!_drain()) return false;
    if (fake_fail()) {
        _error = "MC5_FAKE_GPU_FAIL_AT";
        return false;
    }
    const double t0 = now_us();
    const int DH = desc.DH, heads = (int)desc.num_heads - head_begin;
    // the model's KV heads these q heads read; the cache holds each of them twice
    const int q_per_kv = desc.num_heads / minicpm5_moe_desc::MODEL_KV_HEADS;
    const int copies = desc.num_kv_heads / minicpm5_moe_desc::MODEL_KV_HEADS;
    const int kv0 = head_begin / q_per_kv, kv_heads = (int)minicpm5_moe_desc::MODEL_KV_HEADS - kv0;
    const int L_pad = round_up(L, ROWS), rows = pos0 + L, cap = round_up(pos0 + L_pad, KEYS);
    // sized for the whole cache at once: a longer prompt later does not allocate again
    const size_t kv_elems = (size_t)kv_heads * (kv.MAX_L + ROWS + KEYS) * DH, q_elems = (size_t)heads * L_pad * DH;
    if (!_reserve(q_buf, q_elems, false) || !_reserve(o_buf, q_elems, false) || !_reserve(k_buf, kv_elems, true)
        || !_reserve(v_buf, kv_elems, true)) return false;

    const size_t row_bytes = (size_t)DH * sizeof(bf16), q_row = (size_t)heads * DH;
    copy_rows(q_buf.host, q_row, q + (size_t)head_begin * DH, (size_t)q_stride, L, heads * row_bytes);
    // rows past the last real one are masked or dropped, but have to be finite
    memset((void*)(q_buf.host + L * q_row), 0, (L_pad - L) * heads * row_bytes);
    in_flight = true;   // from here on the GPU may be reading the arrays
    for (int part = 0; part < 2; part++) {
        array& a = part == 0 ? k_buf : v_buf;
        for (int h = 0; h < kv_heads; h++) {
            bf16* dst = a.host + (size_t)h * cap * DH;
            copy_rows(dst, (size_t)DH, kv.row(part, (kv0 + h) * copies, 0), kv.col_row(), rows, row_bytes);
            memset((void*)(dst + (size_t)rows * DH), 0, (cap - rows) * row_bytes);
        }
        if (!_ok(hip->copy_async(a.gpu, a.host, (size_t)kv_heads * cap * row_bytes, HOST_TO_GPU, stream), "copying K and V")) return false;
    }
    copy_us += now_us() - t0;

    // score and sum: 2 x 2 flop per q row, key and dimension
    const double group_flop = (double)HEADS * ROWS * (pos0 + L_pad / 2) * DH * 4;
    const int groups = (round_up(desc.num_heads, HEADS) / HEADS - head_begin / HEADS) * (L_pad / ROWS);
    const int per_dispatch = std::max(1, (int)std::min<double>(groups, flops * DISPATCH_S / group_flop));
    int first_head = head_begin, wg0 = 0, arg_L = L_pad, arg_pos0 = pos0, arg_cap = cap, arg_heads = heads;
    void* args[] = {&q_buf.host, &k_buf.gpu, &v_buf.gpu, &o_buf.host, &first_head, &wg0, &arg_L, &arg_pos0, &arg_cap, &arg_heads};
    for (; wg0 < groups; wg0 += per_dispatch) {
        const unsigned n = (unsigned)std::min(per_dispatch, groups - wg0);
        if (!_ok(hip->launch(kernel, n, 1, 1, THREADS, 1, 1, 0, stream, args, nullptr), "starting the attention kernel")) return false;
    }
    hip->stream_query(stream);   // hands the work to the GPU now, not when somebody waits for it
    cur_L = L;
    cur_head = head_begin;
    cur_flop = group_flop * groups;
    cur_start = t0;
    return true;
}

bool minicpm5_moe_gpu_attention::finish(bf16* out) {
    const double t0 = now_us();
    if (!_drain()) return false;
    const double t1 = now_us();
    wait_us += t1 - t0;
    if (fake_fail()) {
        _error = "MC5_FAKE_GPU_FAIL_AT";
        return false;
    }
    flops = cur_flop / ((t1 - cur_start) * 1e-6);
    const size_t DH = desc.DH, row = (desc.num_heads - cur_head) * DH;
    copy_rows(out + cur_head * DH, desc.DQ, o_buf.host, row, cur_L, row * sizeof(bf16));
    copy_us += now_us() - t1;
    return true;
}
