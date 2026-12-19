// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#pragma once
/// \file qwen3_5vl_prime.hpp
/// \brief qwen3.5-dflash2: the drafter's prime of a prompt on the prefill's mm_acc16 context. A prompt's taps go
///        through fc ([D][NTAP D]) and the layers' k / v projections ([KV_ROW][D]) as two prompt-sized matmuls
///        (512-row rounds), right after the prefill's last layer while the array still holds the mm overlay, instead of
///        8 rows at a time on the drafter's verify overlay (which streams the weights, ~34 MB on the 4B, once per 8 rows).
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
    static constexpr size_t QB = 4736;   // one Q4_K block: 32 rows x 256 k
    int D = 0, NTAP = 0, KIN = 0, KVN = 0;   // the drafter's hidden size, taps, fc's k (NTAP D) and the k / v rows (KV_ROW)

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
        D = df.dims().D;
        NTAP = df.dims().NTAP;
        KIN = NTAP * D;
        KVN = df.dims().KV_ROW();
        if (!df.prime_weights(&fc, &kv) || !a::supports(a::ROUND_M, KIN, D, 0) || !a::supports(a::ROUND_M, D, KVN, 0)) return false;
        const int parts = (int)kv.size(), part_n = KVN / parts;
        fc_bytes = (size_t)(D / 32) * (KIN / 256) * QB;
        const size_t part_bytes = (size_t)(part_n / 32) * (D / 256) * QB;
        mgr = m;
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
        prepare(n);
        tick("setup");
        if (packed_mask == (1u << NTAP) - 1 && packed_p0 == p0 && packed_p1 == p1) {
            // pack_tap() packed and flushed them under the last layers
        } else {
            // the taps' 8-row groups packed while in cache (the rows past n stay as the last run left them: a
            // padding row's output is never read)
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
        }
        packed_mask = 0;
        tick("tap pack");
        // the hidden norm of 8-row groups [g0, g1) of yfc into hq
        auto norm_pack = [&](int g0, int g1) {
            #pragma omp parallel num_threads(a::PACK_THREADS)
            {
                std::vector<float> f((size_t)8 * D);
                std::vector<bf16> g((size_t)8 * D);
                #pragma omp for schedule(static)
                for (int gi = g0; gi < g1; gi++) {
                    const int m = std::min(8, n - 8 * gi);
                    for (int i = 0; i < m * D; i++) f[i] = (float)yfc.data()[(size_t)8 * gi * D + i];
                    df.hidden_norm(f.data(), m);
                    for (int i = 0; i < m * D; i++) g[i] = bf16(f[i]);
                    if (m < 8) std::memset(g.data() + (size_t)m * D, 0, (size_t)(8 - m) * D * sizeof(bf16));
                    a::pack_group(hq.data() + gi * a::x_bytes(8, D), g.data(), D);
                }
            }
            hq.sync_range_to_device_exact(a::x_bytes((size_t)g0 * 8, D), a::x_bytes((size_t)(g1 - g0) * 8, D));
        };
        // QWEN35_NO_PRIME_PIPE=1: fc, the norm, then k / v, each over all rows
        static const bool no_pipe = std::getenv("QWEN35_NO_PRIME_PIPE") != nullptr;
        if (no_pipe || fc_chunk.empty()) {
            fc_app(yfc, xq, w);
            yfc.sync_range_from_device_exact(0, (size_t)n * D * sizeof(bf16));
            tick("fc");
            norm_pack(0, groups);
            tick("norm pack");
            kv_app(ykv, hq, w);
        } else {
            // per 512 rows: fc of every chunk queued; a chunk's norm on the host while the array runs the next
            // chunk's fc or the previous chunk's k / v, then its k / v queued
            const int R = (int)a::ROUND_M, chunks = (n + R - 1) / R;
            std::vector<run_t> fc_runs, kv_runs;
            for (int c = 0; c < chunks; c++) {
                fc_runs.push_back(fc_chunk[c].create_run(yfc, xq, w));
                fc_runs.back().start();
            }
            for (int c = 0; c < chunks; c++) {
                const int r0 = c * R, r1 = std::min(n, r0 + R);
                flm::npu::wait_for_completion(fc_runs[c], "prime_fc");
                yfc.sync_range_from_device_exact((size_t)r0 * D * sizeof(bf16), (size_t)(r1 - r0) * D * sizeof(bf16));
                norm_pack(r0 / 8, (r1 + 7) / 8);
                kv_runs.push_back(kv_chunk[c].create_run(ykv, hq, w));
                kv_runs.back().start();
            }
            tick("fc + norm pack");
            for (auto& r : kv_runs) flm::npu::wait_for_completion(r, "prime_kv");
        }
        ykv.sync_range_from_device_exact(0, (size_t)n * KVN * sizeof(bf16));
        tick("kv");
        lo = p0;
        hi = p1;
    }

    /// tap k of positions [p0, p1) (src: bf16 rows [p1 - p0][D]) into xq's k slice of each 8-row group (bytes
    /// [k x_bytes(8, D), (k + 1) x_bytes(8, D)) of the group), and into the tap ring (ring(pos): its [NTAP][D] row),
    /// while the array runs the next layers; run() of [p0, p1) skips its tap pack once all NTAP taps are packed
    void pack_tap(int k, const bf16* src, int p0, int p1, const std::function<uint16_t*(int pos)>& ring) {
        namespace a = qwen3_5vl_acc16;
        if (packed_p0 != p0 || packed_p1 != p1) packed_mask = 0;
        packed_p0 = p0;
        packed_p1 = p1;
        const int n = p1 - p0, groups = (n + 7) / 8;
        prepare(n);
        #pragma omp parallel num_threads(a::PACK_THREADS)
        {
            std::vector<bf16> g((size_t)8 * D);
            #pragma omp for schedule(static)
            for (int gi = 0; gi < groups; gi++) {
                const int m = std::min(8, n - 8 * gi);
                const bf16* s = src + (size_t)8 * gi * D;
                for (int r = 0; r < m; r++)
                    std::memcpy(ring(p0 + 8 * gi + r) + (size_t)k * D, s + (size_t)r * D, D * sizeof(bf16));
                const bf16* x = s;
                if (m < 8) {
                    std::memcpy(g.data(), s, (size_t)m * D * sizeof(bf16));
                    std::memset(g.data() + (size_t)m * D, 0, (size_t)(8 - m) * D * sizeof(bf16));
                    x = g.data();
                }
                a::pack_group(xq.data() + gi * a::x_bytes(8, KIN) + k * a::x_bytes(8, D), x, D);
            }
        }
        packed_mask |= 1u << k;
        if (packed_mask == (1u << NTAP) - 1) xq.sync_range_to_device_exact(0, a::x_bytes((size_t)groups * 8, KIN));
    }

    const uint16_t* row(int pos) const { return reinterpret_cast<const uint16_t*>(ykv.data()) + (size_t)(pos - lo) * KVN; }

private:
    using run_t = decltype(std::declval<npu_app&>().create_run(std::declval<buffer<bf16>&>(), std::declval<buffer<u8>&>(),
                                                               std::declval<buffer<u8>&>()));
    npu_app_manager* mgr = nullptr;
    std::vector<npu_app> fc_chunk, kv_chunk;   // per 512-row chunk (rows 512 c ..)
    int packed_p0 = -1, packed_p1 = -1;
    unsigned packed_mask = 0;   // taps pack_tap() packed into xq for [packed_p0, packed_p1)

    /// the sequences and buffers for n rows (padded to whole rounds)
    void prepare(int n) {
        namespace a = qwen3_5vl_acc16;
        const uint32_t R = (uint32_t)(n + a::ROUND_M - 1) / a::ROUND_M * a::ROUND_M;
        if (R == rows) return;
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
        // per 512-row chunk c: x / y rows 512 c ..
        while (fc_chunk.size() < R / a::ROUND_M) { fc_chunk.push_back(mgr->create_app()); kv_chunk.push_back(mgr->create_app()); }
        for (uint32_t c = 0; c < R / a::ROUND_M; c++) {
            const size_t r0 = (size_t)c * a::ROUND_M;
            a::gen_mm(fc_chunk[c].seq(), a::ROUND_M, KIN, {{(uint32_t)D, r0 * D}}, 0, 0, a::x_bytes(r0, KIN), false, share);
            a::gen_mm(kv_chunk[c].seq(), a::ROUND_M, D, {{(uint32_t)KVN, r0 * KVN}}, fc_bytes, 0, a::x_bytes(r0, D), false, share);
        }
        rows = R;
        packed_mask = 0;
    }

    // [N/32][K/256] blocks -> per pair of row blocks, per k slice the pair's two blocks
    static void reorder(uint8_t* dst, const uint8_t* src, int N, int K) {
        const int cbs = K / 256, rbs = N / 32;
        size_t o = 0;
        for (int r = 0; r < rbs; r += 2)
            for (int c = 0; c < cbs; c++)
                for (int i = 0; i < 2; i++, o += QB) std::memcpy(dst + o, src + ((size_t)(r + i) * cbs + c) * QB, QB);
    }
};
