// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file minicpm5_moe_gpu_attention_test.cpp
/// \brief The GPU's heads of the MiniCPM5 prefill attention against the host's reference
///        (minicpm5_moe_cpu::attention), for the shapes the prefill uses. Needs a Radeon GPU, not an NPU.
/// \note Build and run (Developer PowerShell, in FLM_DLL/; the paths are cmake/flm_xrt_win.cmake's):
///         cl /std:c++20 /O2 /arch:AVX512 /fp:fast /openmp /EHsc /MT /DUSEAVX2=1 /DUSEAVX512=1 /DDISABLE_ABI_CHECK=1 /D__WINDOWS__
///            /I include /I detail\minicpm5_moe_npu /I ..\aie2p-launchlib\launchlib\include
///            /I C:\dev\XRT\src\runtime_src\core\include /I C:\dev\boost_1_88_0
///            tests\minicpm5_moe_gpu_attention_test.cpp detail\minicpm5_moe_npu\minicpm5_moe_gpu_attention.cpp
///            /link /LIBPATH:C:\dev\xrtNPUfromDLL xrt_coreutil.lib
///       Exit code 0: every case passed, 1: one failed, 77: no usable GPU.
///       `... time <keys> <heads> [<ms>]` prints how long 4096 q rows take instead, after a pause of <ms> each
///       time: in a prompt the GPU is idle while the NPU computes the rest of a layer.
#include <chrono>
#include <cstdio>
#include <limits>
#include <random>
#include <thread>
#include "minicpm5_moe_cpu_functions.hpp"
#include "minicpm5_moe_gpu_attention.hpp"

namespace {
using gpu_attention = minicpm5_moe_gpu_attention;

double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

/// How a strict case differs from unit normal K and V. Its rows need a cosine of 0.99999, and their length
/// within 0.3% too: a cosine does not see a wrong sum of the softmax.
struct extremes {
    float v_scale = 1.0f;
    float qk_dim = 1.0f;    // one dimension of every q and k
    float v_keys = 1.0f;    // V of every 97th key, the first one included
};

/// q rows and one layer's KV cache in the engine's layout, each model KV head stored twice.
/// What the attention must not use is NaN: the k, v and gate around each q row, the cache after `rows`.
struct inputs {
    std::vector<bf16> kvqg, cache;
    const bf16* q;
    int q_stride;
    minicpm5_moe_cpu::kv_cache_view kv;
    inputs(const minicpm5_moe_desc& desc, int L, int rows, uint32_t MAX_L, float q_scale, const extremes& x = {}) {
        std::vector<bf16> values(1 << 16);
        std::mt19937 rnd(7);
        std::normal_distribution<float> unit;
        for (bf16& v : values) v = (bf16)unit(rnd);
        const bf16 unused = (bf16)std::numeric_limits<float>::quiet_NaN();
        q_stride = minicpm5_moe_cpu::kvqg_stride(desc);
        kvqg.assign((size_t)L * q_stride, unused);
        q = kvqg.data() + desc.DK + desc.DV;
        for (size_t i = 0; i < (size_t)L * desc.DQ; i++)
            kvqg[desc.DK + desc.DV + i / desc.DQ * q_stride + i % desc.DQ] = (bf16)((float)values[(i * 7 + i / 65521) & 0xffff] * q_scale);
        cache.assign(desc.get_kv_cache_alloc_elems(MAX_L), unused);
        kv.base = cache.data();
        kv.MAX_L = MAX_L;
        kv.DH = desc.DH;
        kv.heads_per_col = desc.num_kv_heads / minicpm5_moe_desc::ATTN_COLS;
        for (int part = 0; part < 2; part++)
            for (int h = 0; h < (int)desc.num_kv_heads; h++)
                for (int j = 0; j < rows; j++)
                    for (int d = 0; d < (int)desc.DH; d++)
                        kv.row(part, h, j)[d] = values[((size_t)(part * 2 + h / 2) * 7919 + (size_t)j * 131 + (size_t)j / 509 + d * 3) & 0xffff];
        if (x.qk_dim != 1.0f)
            for (size_t i = 5; i < (size_t)L * desc.DQ; i += desc.DH) {
                bf16& v = kvqg[desc.DK + desc.DV + i / desc.DQ * q_stride + i % desc.DQ];
                v = (bf16)((float)v * x.qk_dim);
            }
        for (int h = 0; h < (int)desc.num_kv_heads; h++)
            for (int j = 0; j < rows; j++) {
                if (x.qk_dim != 1.0f) kv.row(0, h, j)[5] = (bf16)((float)kv.row(0, h, j)[5] * x.qk_dim);
                const float s = x.v_scale * (j % 97 == 0 ? x.v_keys : 1.0f);
                for (int d = 0; s != 1.0f && d < (int)desc.DH; d++) kv.row(1, h, j)[d] = (bf16)((float)kv.row(1, h, j)[d] * s);
            }
    }
};

bool check(gpu_attention& gpu, const minicpm5_moe_desc& desc, int L, int pos0, uint32_t MAX_L, int head_begin, float q_scale,
           const extremes* strict = nullptr) {
    const inputs in(desc, L, pos0 + L, MAX_L, q_scale, strict ? *strict : extremes());
    const bf16 untouched = (bf16)-123.0f;
    std::vector<bf16> out((size_t)L * desc.DQ, untouched), ref(out.size());
    if (!gpu.start(in.q, in.q_stride, in.kv, L, pos0, head_begin) || !gpu.finish(out.data())) {
        printf("FAIL  L %d pos0 %d heads %d..: %s\n", L, pos0, head_begin, gpu.error().c_str());
        return false;
    }
    minicpm5_moe_cpu::attention(ref.data(), in.q, in.q_stride, in.kv, L, pos0, desc.num_heads, desc.num_kv_heads);
    // the worst single row of a head, so that one wrong row does not hide in the average
    double worst = 1.0, length = 0.0;
    bool others = true;
    for (int l = 0; l < L; l++)
        for (int h = 0; h < (int)desc.num_heads; h++) {
            const bf16 *a = &out[(size_t)l * desc.DQ + h * desc.DH], *b = &ref[(size_t)l * desc.DQ + h * desc.DH];
            double ab = 0, aa = 0, bb = 0;
            for (int d = 0; d < (int)desc.DH; d++) {
                const double x = (float)a[d], y = (float)b[d];
                ab += x * y; aa += x * x; bb += y * y;
                if (h < head_begin && x != (float)untouched) others = false;
            }
            if (h >= head_begin) worst = std::min(worst, ab / std::sqrt(aa * bb));   // NaN fails below
            if (h >= head_begin && !(ab / std::sqrt(aa * bb) > -2)) worst = -2;
            if (h >= head_begin) length = std::max(length, std::abs(std::sqrt(aa / bb) - 1));
        }
    const bool ok = worst > 0.999 && others && (!strict || (worst >= 0.99999 && length < 0.003));
    printf("%s  L %4d pos0 %5d MAX_L %6u heads %2d..31 q x %-4g worst row cos %.6f%s\n", ok ? "ok  " : "FAIL", L, pos0, MAX_L,
           head_begin, q_scale, worst, others ? "" : ", other heads were written");
    if (strict) printf("      strict: length off by %.3f%%, V x %g, one q and k dimension x %g, V of some keys x %g\n", length * 100,
                       strict->v_scale, strict->qk_dim, strict->v_keys);
    return ok;
}
}  // namespace

int main(int argc, char** argv) {
    minicpm5_moe_desc desc{};
    desc.DH = minicpm5_moe_desc::KERNEL_DH;
    desc.num_heads = minicpm5_moe_desc::KERNEL_HEADS;
    desc.num_kv_heads = minicpm5_moe_desc::KERNEL_KV_HEADS;
    desc.DQ = desc.DH * desc.num_heads;
    desc.DK = desc.DV = desc.DH * desc.num_kv_heads;
    std::string why;
    // a model of another shape is refused, before HIP is loaded
    minicpm5_moe_desc small_heads = desc, more_heads = desc;
    small_heads.DH = 64;
    more_heads.num_heads = 48;
    for (const minicpm5_moe_desc* other : {&small_heads, &more_heads}) {
        why.clear();
        if (gpu_attention::create(*other, why) || why.find("its kernel is built for") == std::string::npos) {
            printf("FAIL  a model with %u heads of %u was not refused: %s\n", other->num_heads, other->DH, why.c_str());
            return 1;
        }
    }
    why.clear();
    const double t0 = now_ms();
    std::unique_ptr<gpu_attention> gpu = gpu_attention::create(desc, why);
    if (!gpu) {
        printf("skipped: %s\n", why.c_str());
        return 77;
    }
    printf("%s, ready after %.0f ms\n", gpu->device().c_str(), now_ms() - t0);

    if (argc >= 4 && std::string(argv[1]) == "time") {
        const int n = std::atoi(argv[2]), heads = std::atoi(argv[3]), L = std::min(4096, n), begin = desc.num_heads - heads;
        const std::chrono::milliseconds pause(argc > 4 ? std::atoi(argv[4]) : 0);
        const inputs in(desc, L, n, n, 1.0f);
        std::vector<bf16> out((size_t)L * desc.DQ);
        std::vector<double> ms;
        for (int i = 0; i < 40; i++) {   // more than the 28 layers of a chunk
            std::this_thread::sleep_for(pause);
            const double t = now_ms();
            if (!gpu->start(in.q, in.q_stride, in.kv, L, n - L, begin) || !gpu->finish(out.data())) break;
            ms.push_back(now_ms() - t);
            printf("%.1f ", ms.back());
        }
        if (!ms.empty()) {
            const double copies = gpu->copy_us / 1000 / ms.size();
            std::sort(ms.begin(), ms.end());
            const double mid = ms[ms.size() / 2];
            printf("\n%d keys, %d heads: %.1f ms (%.1f .. %.1f, host copies %.1f), %.2f TF/s with the copies\n", n, heads, mid, ms.front(),
                   ms.back(), copies, (double)L * (n - L / 2) * desc.DH * 4 * heads / mid / 1e9);
        }
        if (!gpu->error().empty()) printf("%s\n", gpu->error().c_str());
        return gpu->error().empty() ? 0 : 1;
    }

    bool ok = true;
    for (int head_begin : {0, 4, 12, 16, 20, 28}) ok &= check(*gpu, desc, 256, 512, 4096, head_begin, 1.0f);
    ok &= check(*gpu, desc, 1, 0, 4096, 16, 1.0f);          // one token
    ok &= check(*gpu, desc, 100, 0, 4096, 16, 1.0f);        // a chunk that ends inside a block
    ok &= check(*gpu, desc, 1000, 1, 4096, 8, 1.0f);        // and starts inside one
    ok &= check(*gpu, desc, 257, 1983, 4096, 16, 4.0f);     // sharp softmax
    ok &= check(*gpu, desc, 1024, 3072, 4096, 16, 1.0f);    // to the end of the cache
    ok &= check(*gpu, desc, 1023, 7170, 8193, 4, 2.0f);     // larger cache than before: the arrays grow
    ok &= check(*gpu, desc, 64, 65400, 131072, 16, 1.0f);
    // the end of the largest cache. One token first: it makes the GPU look slow, so this one is cut into many dispatches
    ok &= check(*gpu, desc, 1, 0, 131072, 4, 1.0f);
    ok &= check(*gpu, desc, 200, 130872, 131072, 4, 1.0f);
    // The NPU fails while the GPU works: nobody collects that result, and the next one is still right,
    // although the lost one had NaN where this one's padding is.
    {
        const inputs lost(desc, 1024, 1000, 4096, 3.0f);
        ok &= gpu->start(lost.q, lost.q_stride, lost.kv, 1024, 3072, 4);
        ok &= check(*gpu, desc, 500, 512, 4096, 16, 1.0f);
    }
    gpu->trim();
    ok &= check(*gpu, desc, 256, 512, 4096, 20, 1.0f);      // the arrays are made again

    const extremes none;
    for (int L : {31, 32, 33, 127, 128, 129}) ok &= check(*gpu, desc, L, 0, 4096, 16, 1.0f, &none);   // around the block sizes
    for (int L : {127, 128, 129}) ok &= check(*gpu, desc, L, 1983, 4096, 16, 1.0f, &none);
    for (int pos0 : {31, 32, 33, 63, 64, 65, 4095}) ok &= check(*gpu, desc, 130, pos0, 8192, 16, 1.0f, &none);
    for (int head_begin : {0, 1, 13, 18, 31}) ok &= check(*gpu, desc, 129, 1983, 4096, head_begin, 1.0f, &none);
    for (float q_scale : {0.0f, 0.1f, 16.0f, 256.0f}) ok &= check(*gpu, desc, 257, 4095, 8192, 16, q_scale, &none);   // all keys alike .. one key
    // V stays within fp16: the kernel's P V needs that
    const extremes extreme[] = {{10000.0f, 1.0f, 1.0f}, {0.001f, 1.0f, 1.0f}, {1.0f, 30.0f, 1.0f}, {1.0f, 1.0f, 1000.0f}, {10.0f, 10.0f, 100.0f}};
    for (const extremes& x : extreme) ok &= check(*gpu, desc, 257, 4095, 8192, 16, 1.0f, &x);
    ok &= check(*gpu, desc, 129, 130943, 131072, 4, 1.0f, &none);   // the last keys of the largest cache
    ok &= check(*gpu, desc, 129, 130943, 131072, 16, 0.1f, &none);
    printf(ok ? "all passed\n" : "FAILED\n");
    return ok ? 0 : 1;
}
