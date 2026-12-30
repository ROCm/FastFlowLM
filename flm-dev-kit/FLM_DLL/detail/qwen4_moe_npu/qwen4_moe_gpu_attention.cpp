// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#include "qwen4_moe_gpu_attention.hpp"
#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <thread>
#include <type_traits>
#ifdef _WIN32
#include "qwen4_moe_gpu_attention_code.hpp"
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
// Fixed by the embedded kernels; dimensions are not part of the driver ABI.
constexpr int NH = 16, NKV = 2, DH = 256, QD = NH * DH, KVD = NKV * DH, Q_PER_KV = NH / NKV;
constexpr int HEADS = 4, ROWS = 32, KEYS = 32, DENSE_THREADS = 256, SPARSE_THREADS = 64;
constexpr int HIP_NOT_READY = 600, HOST_TO_GPU = 1;
constexpr double WAIT_US = 60e6;
constexpr double DISPATCH_WORK = 4e10;  // conservative work budget to avoid long desktop/watchdog stalls

double now_us() {
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

uint16_t bf16(float x) {
    const uint32_t bits = std::bit_cast<uint32_t>(x);
    return uint16_t((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
}

// Same fallback hook as WP-84: K counts start and finish calls together, once per process.
bool fake_fail() {
    static const int at = [] { const char* v = std::getenv("Q4M_FAKE_GPU_FAIL_AT"); return v ? std::atoi(v) : 0; }();
    static std::atomic<unsigned> calls{0};
    return at > 0 && ++calls == (unsigned)at;
}
}  // namespace

// HIP 7 driver ABI, loaded as in MiniCPM5 WP-84 (2a13e1659). Keep the runtime alive for the process.
struct gpu_attention::hip_api {
    int (*init)(unsigned);
    int (*get_device)(int*);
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
    int (*stream_create)(void**, unsigned);
    int (*stream_destroy)(void*);
    int (*stream_query)(void*);

    static const hip_api* get() {
#ifdef _WIN32
        static hip_api api{};
        static const bool loaded = [] {
            // If a GPU backend already loaded its own copy, use the same runtime.
            HMODULE dll = GetModuleHandleW(L"amdhip64_7.dll");
            if (!dll) dll = LoadLibraryExW(L"amdhip64_7.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
            if (!dll) return false;
            auto find = [dll](auto& f, const char* name) {
                f = reinterpret_cast<std::remove_reference_t<decltype(f)>>(GetProcAddress(dll, name));
                return f != nullptr;
            };
            return find(api.init, "hipInit") && find(api.get_device, "hipGetDevice")
                && find(api.device_name, "hipDeviceGetName") && find(api.error_string, "hipGetErrorString")
                && find(api.module_load, "hipModuleLoadData") && find(api.module_unload, "hipModuleUnload")
                && find(api.get_function, "hipModuleGetFunction") && find(api.launch, "hipModuleLaunchKernel")
                && find(api.gpu_alloc, "hipMalloc") && find(api.gpu_free, "hipFree")
                && find(api.host_alloc, "hipHostMalloc") && find(api.host_free, "hipHostFree")
                && find(api.copy_async, "hipMemcpyAsync") && find(api.stream_create, "hipStreamCreateWithFlags")
                && find(api.stream_destroy, "hipStreamDestroy") && find(api.stream_query, "hipStreamQuery");
        }();
        return loaded ? &api : nullptr;
#else
        return nullptr;
#endif
    }
};

std::unique_ptr<gpu_attention> gpu_attention::create(std::string& why) {
#ifdef _WIN32
    std::unique_ptr<gpu_attention> gpu(new gpu_attention);
    gpu->hip = hip_api::get();
    if (!gpu->hip) {
        why = "no HIP 7 runtime (amdhip64_7.dll comes with the Radeon driver for Windows)";
        return nullptr;
    }
    const auto& hip = *gpu->hip;
    char name[256] = {};
    int device = 0;
    if (!gpu->ok(hip.init(0), "hipInit") || !gpu->ok(hip.get_device(&device), "hipGetDevice")
        || !gpu->ok(hip.device_name(name, sizeof(name), device), "hipDeviceGetName")
        || !gpu->ok(hip.module_load(&gpu->module, qwen4_moe_gpu_attention_code), "loading gfx11-generic kernels")
        || !gpu->ok(hip.get_function(&gpu->dense, gpu->module, "qwen4_moe_dense_attention"), "finding the dense kernel")
        || !gpu->ok(hip.get_function(&gpu->sparse, gpu->module, "qwen4_moe_sparse_attention"), "finding the sparse kernel")
        || !gpu->ok(hip.stream_create(&gpu->stream, 1 /* hipStreamNonBlocking */), "hipStreamCreateWithFlags")) {
        why = gpu->error_;
        return nullptr;
    }
    gpu->device_ = name;
    why.clear();
    return gpu;
#else
    why = "Qwen4 GPU attention requires the Windows Radeon HIP 7 runtime";
    return nullptr;
#endif
}

gpu_attention::~gpu_attention() {
    try { trim(); } catch (...) { return; }
    if (poisoned) return;  // A lost/stuck stream may still reference these resources.
    if (stream) hip->stream_destroy(stream);
    if (module) hip->module_unload(module);
}

void gpu_attention::trim() {
    pending = false;
    if (!drain()) return;
    for (buffer* b : {&query, &gate, &keys, &values, &metadata, &result}) release(*b);
}

bool gpu_attention::ok(int status, const char* what) {
    if (status == 0) return true;
    const char* detail = hip->error_string(status);
    error_ = std::string(what) + " failed: " + (detail ? detail : "HIP error") + " (" + std::to_string(status) + ")";
    return false;
}

bool gpu_attention::reserve(buffer& b, size_t bytes, bool copy_to_gpu) {
    if (bytes <= b.bytes) return true;
    release(b);
    if (!ok(hip->host_alloc(&b.host, bytes, 0), "hipHostMalloc")
        || (copy_to_gpu && !ok(hip->gpu_alloc(&b.gpu, bytes), "hipMalloc"))) {
        release(b);
        return false;
    }
    b.bytes = bytes;
    return true;
}

void gpu_attention::release(buffer& b) {
    if (b.host) hip->host_free(b.host);
    if (b.gpu) hip->gpu_free(b.gpu);
    b = {};
}

bool gpu_attention::upload(const buffer& b, size_t bytes) {
    return ok(hip->copy_async(b.gpu, b.host, bytes, HOST_TO_GPU, stream), "hipMemcpyAsync");
}

bool gpu_attention::drain() {
    if (poisoned) return false;
    if (!in_flight) return true;
    const double deadline = now_us() + WAIT_US;
    int status;
    while ((status = hip->stream_query(stream)) == HIP_NOT_READY) {
        if (now_us() > deadline) {
            poisoned = true;
            error_ = "the attention GPU stream did not finish within 60 s";
            return false;
        }
        std::this_thread::yield();
    }
    in_flight = false;
    poisoned = status != 0;
    return ok(status, "the attention GPU stream");
}

bool gpu_attention::start(const float* qf, const uint16_t* kc, const uint16_t* vc, int P0, int T, int head_begin,
                          const std::vector<std::vector<int>>& sel) {
    pending = false;
    if (!drain()) return false;
    error_.clear();
    if (fake_fail()) { error_ = "Q4M_FAKE_GPU_FAIL_AT"; return false; }
    constexpr int MAX = std::numeric_limits<int>::max();
    if (!qf || !kc || !vc || T <= 0 || T > MAX / 4 || P0 < 0 || P0 > MAX - T - KEYS
        || head_begin < 0 || head_begin >= NH || head_begin % HEADS || sel.size() != (size_t)T) {
        error_ = "invalid Qwen4 attention input shape or head split";
        return false;
    }
    const double t0 = now_us();
    int dense_rows = 0, sparse_rows = 0;
    size_t selections = 0, most_selected = 0;
    for (int t = 0; t < T; ++t) {
        const auto& row = sel[t];
        if (row.empty()) { ++dense_rows; continue; }
        ++sparse_rows;
        int last = -1;
        for (const int k : row) {
            if (k <= last || k > P0 + t) {
                error_ = "selection keys must be increasing and within the query's causal prefix";
                return false;
            }
            last = k;
        }
        selections += row.size();
        most_selected = std::max(most_selected, row.size());
        if (selections > (size_t)(MAX - KEYS)) { error_ = "too many selection keys"; return false; }
    }
    const int kv0 = head_begin / Q_PER_KV, kv_heads = NKV - kv0;
    const int positions = P0 + T, cap = (positions + KEYS - 1) / KEYS * KEYS;
    const size_t qs = (NH - head_begin) * DH, q_elems = (size_t)T * qs;
    const size_t kv_bytes = (size_t)kv_heads * cap * DH * sizeof(uint16_t);
    const size_t meta_bytes = ((size_t)dense_rows + (size_t)sparse_rows * 3 + selections) * sizeof(int);
    if (!reserve(query, q_elems * sizeof(uint16_t), true) || !reserve(gate, q_elems * sizeof(float), false)
        || !reserve(keys, kv_bytes, true) || !reserve(values, kv_bytes, true) || !reserve(metadata, meta_bytes, true)
        || !reserve(result, q_elems * sizeof(float), false)) return false;

    auto* q = static_cast<uint16_t*>(query.host);
    auto* g = static_cast<float*>(gate.host);
    for (int t = 0; t < T; ++t) {
        const float* src = qf + (size_t)t * (2 * QD) + head_begin * DH;
        for (size_t i = 0; i < qs; ++i) q[(size_t)t * qs + i] = bf16(src[i]);
        std::memcpy(g + (size_t)t * qs, src + QD, qs * sizeof(float));
    }
    auto pack_kv = [&](buffer& buf, const uint16_t* src) {
        auto* dst = static_cast<uint16_t*>(buf.host);
        for (int h = 0; h < kv_heads; ++h, dst += (size_t)cap * DH) {
            for (int p = 0; p < positions; ++p)
                std::memcpy(dst + (size_t)p * DH, src + (size_t)p * KVD + (kv0 + h) * DH, DH * sizeof(uint16_t));
            std::memset(dst + (size_t)positions * DH, 0, (cap - positions) * DH * sizeof(uint16_t));
        }
    };
    pack_kv(keys, kc);
    pack_kv(values, vc);
    auto* d = static_cast<int*>(metadata.host);
    auto* s = d + dense_rows;
    auto* indices = s + (size_t)sparse_rows * 3;
    int next = 0;
    for (int t = 0; t < T; ++t) {
        const auto& row = sel[t];
        if (row.empty()) { *d++ = t; continue; }
        *s++ = t;
        *s++ = next;
        std::memcpy(indices + next, row.data(), row.size() * sizeof(int));
        next += (int)row.size();
        *s++ = next;
    }
    in_flight = true;
    if (!upload(query, q_elems * sizeof(uint16_t)) || !upload(keys, kv_bytes) || !upload(values, kv_bytes)
        || !upload(metadata, meta_bytes)) return false;
    copy_us += now_us() - t0;

    auto launch = [&](void* kernel, unsigned threads, int groups, double work, int& wg0, void** args) {
        if (!groups) return true;
        const int batch = std::max(1, (int)std::min<double>(groups, DISPATCH_WORK / work));
        for (wg0 = 0; wg0 < groups;) {
            const int n = std::min(batch, groups - wg0);
            if (!ok(hip->launch(kernel, n, 1, 1, threads, 1, 1, 0, stream, args, nullptr), "launching attention kernel")) return false;
            wg0 += n;
        }
        return true;
    };
    int arg_cap = cap, wg0 = 0;
    auto* dense_map = static_cast<int*>(metadata.gpu);
    auto* sparse_map = dense_map + dense_rows;
    auto* sparse_indices = sparse_map + (size_t)sparse_rows * 3;
    void* d_args[] = {&query.gpu, &gate.host, &keys.gpu, &values.gpu, &result.host, &dense_map,
                      &dense_rows, &P0, &arg_cap, &head_begin, &wg0};
    void* s_args[] = {&query.gpu, &gate.host, &keys.gpu, &values.gpu, &result.host, &sparse_map,
                      &sparse_indices, &arg_cap, &head_begin, &wg0};
    if (!launch(dense, DENSE_THREADS, (dense_rows + ROWS - 1) / ROWS * (NH - head_begin) / HEADS,
                (double)ROWS * HEADS * cap * DH * 4, wg0, d_args)
        || !launch(sparse, SPARSE_THREADS, sparse_rows * kv_heads, (double)std::max<size_t>(16, most_selected) * 16 * DH * 16,
                   wg0, s_args)) return false;
    const int status = hip->stream_query(stream);  // Submit while the caller is still heading to its other work.
    if (status != 0 && status != HIP_NOT_READY) {
        poisoned = true;
        return ok(status, "submitting the attention GPU stream");
    }
    rows = T;
    first_head = head_begin;
    pending = true;
    return true;
}

bool gpu_attention::finish(float* out, const float*) {
    const bool collect = pending;
    pending = false;
    const double t0 = now_us();
    if (!drain()) return false;
    const double t1 = now_us();
    wait_us += t1 - t0;
    if (!collect) { error_ = "no pending Qwen4 attention result"; return false; }
    if (!out) { error_ = "missing Qwen4 attention output"; return false; }
    if (fake_fail()) { error_ = "Q4M_FAKE_GPU_FAIL_AT"; return false; }
    const size_t width = (NH - first_head) * DH;
    const auto* src = static_cast<const float*>(result.host);
    for (int t = 0; t < rows; ++t)
        std::memcpy(out + (size_t)t * QD + first_head * DH, src + (size_t)t * width, width * sizeof(float));
    copy_us += now_us() - t1;
    return true;
}

}  // namespace q4m
