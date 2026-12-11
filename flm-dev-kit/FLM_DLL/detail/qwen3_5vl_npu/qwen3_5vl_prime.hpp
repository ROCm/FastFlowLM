// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#pragma once
/// \file qwen3_5vl_prime.hpp
/// \brief qwen3.5-dflash2: the drafter's prime of a prompt on the prefill's mm_acc16 context. A prompt's taps go
///        through fc ([D][NTAP D]) and the 5 layers' k / v projections ([KV_ROW][D]) as two prompt-sized matmuls
///        (512-row rounds), right after the prefill's last layer while the array still holds the mm overlay, instead of
///        8 rows at a time on the drafter's verify overlay (which streams the ~34 MB of weights once per 8 rows).
///        The host does the hidden norm between the two; the k / v rows wait in ykv for the first cycle's
///        drafter::extend_kv. QWEN35_PRIME_8ROW=1 keeps the 8-row prime.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <vector>

#include "buffer.hpp"
#include "npu_utils/npu_utils.hpp"
#include "qwen3_5vl_acc16.hpp"
#include "speculate/dflash2_draft.hpp"
#include "typedef.hpp"

struct qwen3_5vl_prime {
    static constexpr int D = qwen35_dflash2::D, KIN = qwen35_dflash2::NTAP * qwen35_dflash2::D, KVN = qwen35_dflash2::KV_ROW;
    static constexpr size_t QB = 4736;   // one Q4_K block: 32 rows x 256 k

    npu_app fc_app, kv_app;
    buffer<u8> w;            // fc, then the k / v projections: pairs of 32-row blocks interleaved per k slice
    buffer<u8> xq, hq;       // bfp16 x of fc (the taps) and of the k / v projections (the normed fc output)
    buffer<bf16> yfc, ykv;
    size_t fc_bytes = 0;
    uint32_t rows = 0;       // the padded rows the sequences and buffers are for
    int lo = 0, hi = 0;      // positions whose k / v rows ykv holds, row pos - lo
    bool share = false;      // the context runs mm_acc16s.xclbin (gen_mm's share)

    /// the drafter's fc / k / v blocks into the acc16 weight layout; false: not Q4_K, or a shape the unit lacks
    bool init(npu_app_manager* m, const qwen35_dflash2::drafter& df) {
        namespace a = qwen3_5vl_acc16;
        const uint8_t* fc = nullptr;
        std::vector<const uint8_t*> kv;
        if (!df.prime_weights(&fc, &kv) || !a::supports(a::ROUND_M, KIN, D, 0) || !a::supports(a::ROUND_M, D, KVN, 0)) return false;
        const int parts = (int)kv.size(), part_n = KVN / parts;
        fc_bytes = (size_t)(D / 32) * (KIN / 256) * QB;
        const size_t part_bytes = (size_t)(part_n / 32) * (D / 256) * QB;
        fc_app = m->create_app();
        kv_app = m->create_app();
        w = fc_app.create_bo_buffer<u8>(fc_bytes + parts * part_bytes);
        reorder(w.data(), fc, D, KIN);
        for (int p = 0; p < parts; p++) reorder(w.data() + fc_bytes + p * part_bytes, kv[p], part_n, D);
        w.sync_to_device();
        return true;
    }

    /// k / v rows of positions [p0, p1) from their taps (tap(pos): bf16 [NTAP][D]); the array must hold the mm overlay
    void run(const qwen35_dflash2::drafter& df, const std::function<const uint16_t*(int pos)>& tap, int p0, int p1) {
        namespace a = qwen3_5vl_acc16;
#ifdef QWEN3_5VL_PREFILL_PROFILE
        auto t0 = std::chrono::steady_clock::now();
        auto tick = [&t0](const char* s) {
            auto t = std::chrono::steady_clock::now();
            fprintf(stderr, "[prime-prof] %s %.3f ms\n", s, std::chrono::duration<double, std::milli>(t - t0).count());
            t0 = t;
        };
#else
        auto tick = [](const char*) {};
#endif
        lo = hi = 0;
        const int n = p1 - p0, groups = (n + 7) / 8;
        const uint32_t R = (uint32_t)(n + a::ROUND_M - 1) / a::ROUND_M * a::ROUND_M;
        if (R != rows) {
            a::gen_mm(fc_app.seq(), R, KIN, {{(uint32_t)D, 0}}, 0, 0, 0, false, share);
            a::gen_mm(kv_app.seq(), R, D, {{(uint32_t)KVN, 0}}, fc_bytes, 0, 0, false, share);
            xq = fc_app.create_bo_buffer<u8>(a::x_bytes(R, KIN));
            hq = fc_app.create_bo_buffer<u8>(a::x_bytes(R, D));
            yfc = fc_app.create_bo_buffer<bf16>((size_t)R * D);
            ykv = fc_app.create_bo_buffer<bf16>((size_t)R * KVN);
            // zero padding rows; NPU outputs flushed so no dirty zero-fill lines are evicted over them later
            std::memset(xq.data(), 0, xq.size());
            std::memset(hq.data(), 0, hq.size());
            xq.sync_to_device(); hq.sync_to_device(); yfc.sync_to_device(); ykv.sync_to_device();
            rows = R;
        }
        tick("setup");
        // the taps' 8-row groups packed while in cache (the rows past n stay as the last run left them: a padding
        // row's output is never read)
        #pragma omp parallel num_threads(a::PACK_THREADS)
        {
            std::vector<bf16> g((size_t)8 * KIN);
            #pragma omp for schedule(static)
            for (int gi = 0; gi < groups; gi++) {
                const int m = std::min(8, n - 8 * gi);
                for (int r = 0; r < m; r++) std::memcpy(g.data() + (size_t)r * KIN, tap(p0 + 8 * gi + r), KIN * sizeof(bf16));
                if (m < 8) std::memset(g.data() + (size_t)m * KIN, 0, (size_t)(8 - m) * KIN * sizeof(bf16));
                a::pack_group(xq.data() + gi * a::x_bytes(8, KIN), g.data(), KIN);
            }
        }
        xq.sync_range_to_device_exact(0, a::x_bytes((size_t)groups * 8, KIN));
        tick("tap pack");
        fc_app(yfc, xq, w);
        yfc.sync_range_from_device_exact(0, (size_t)n * D * sizeof(bf16));
        tick("fc");
        #pragma omp parallel num_threads(a::PACK_THREADS)
        {
            std::vector<float> f((size_t)8 * D);
            std::vector<bf16> g((size_t)8 * D);
            #pragma omp for schedule(static)
            for (int gi = 0; gi < groups; gi++) {
                const int m = std::min(8, n - 8 * gi);
                for (int i = 0; i < m * D; i++) f[i] = (float)yfc.data()[(size_t)8 * gi * D + i];
                df.hidden_norm(f.data(), m);
                for (int i = 0; i < m * D; i++) g[i] = bf16(f[i]);
                if (m < 8) std::memset(g.data() + (size_t)m * D, 0, (size_t)(8 - m) * D * sizeof(bf16));
                a::pack_group(hq.data() + gi * a::x_bytes(8, D), g.data(), D);
            }
        }
        hq.sync_range_to_device_exact(0, a::x_bytes((size_t)groups * 8, D));
        tick("norm pack");
        kv_app(ykv, hq, w);
        ykv.sync_range_from_device_exact(0, (size_t)n * KVN * sizeof(bf16));
        tick("kv");
        lo = p0;
        hi = p1;
    }

    const uint16_t* row(int pos) const { return reinterpret_cast<const uint16_t*>(ykv.data()) + (size_t)(pos - lo) * KVN; }

private:
    // [N/32][K/256] blocks -> per pair of row blocks, per k slice the pair's two blocks
    static void reorder(uint8_t* dst, const uint8_t* src, int N, int K) {
        const int cbs = K / 256, rbs = N / 32;
        size_t o = 0;
        for (int r = 0; r < rbs; r += 2)
            for (int c = 0; c < cbs; c++)
                for (int i = 0; i < 2; i++, o += QB) std::memcpy(dst + o, src + ((size_t)(r + i) * cbs + c) * QB, QB);
    }
};
