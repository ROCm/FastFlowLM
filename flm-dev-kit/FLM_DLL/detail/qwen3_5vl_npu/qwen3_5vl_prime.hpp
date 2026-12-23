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
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <immintrin.h>
#include <utility>
#include <vector>

#include "buffer.hpp"
#include "npu_utils/npu_utils.hpp"
#include "qwen3_5vl_acc16.hpp"
#include "speculate/dflash2_draft.hpp"
#include "typedef.hpp"

struct qwen3_5vl_prime {
    static constexpr size_t QB = 4736;   // one Q4_K block: 32 rows x 256 k
    int D = 0, NTAP = 0, KIN = 0, KVN = 0;   // the drafter's hidden size, taps, fc's k (NTAP D) and the k / v rows (KV_ROW)

    struct fc_part {
        int tap0 = 0, ntaps = 0, K = 0;
        size_t w_off = 0, xq_off = 0;
    };
    std::vector<fc_part> fc_parts;           // K-split parts of fc (1 when KIN < 64 x 256; >1 on 9B where KIN = 128 x 256)
    std::vector<npu_app> fc_app;             // per part (non-pipelined path)
    npu_app kv_app;
    buffer<u8> w;            // fc (per part), then the k / v projections: pairs of 32-row blocks interleaved per k slice
    buffer<u8> xq, hq;       // bfp16 x of fc (the taps, per part) and of the k / v projections (the normed fc output)
    buffer<bf16> yfc, ykv;   // yfc holds P x cap_rows x D partial sums; ykv holds cap_rows x KVN
    size_t fc_bytes = 0;
    uint32_t cap_rows = 0;   // grow-only BO / chunk capacity (whole rounds)
    uint32_t app_rows = 0;   // rows fc_app / kv_app were built for (non-pipelined path)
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
        if (!df.prime_weights(&fc, &kv) || NTAP <= 0 || NTAP > 64 || !a::supports(a::ROUND_M, D, KVN, 0)) return false;
        fc_parts.clear();
        if (a::supports(a::ROUND_M, KIN, D, 0)) {
            fc_parts.push_back({0, NTAP, KIN, 0, 0});
        } else {
            // QWEN35_NO_PRIME_KSPLIT=1 disables K-chunked fc and falls back to 8-row prime when KIN >= 64 x 256
            if (std::getenv("QWEN35_NO_PRIME_KSPLIT") != nullptr) return false;
            const int max_taps = (63 * (int)a::K_SLICE) / D;
            if (max_taps < 1 || D % (int)a::K_SLICE != 0) return false;
            size_t woff = 0;
            for (int t = 0; t < NTAP; ) {
                const int nt = std::min(max_taps, NTAP - t);
                const int kp = nt * D;
                if (!a::supports(a::ROUND_M, kp, D, 0)) return false;
                fc_parts.push_back({t, nt, kp, woff, 0});
                woff += (size_t)(D / 32) * (kp / 256) * QB;
                t += nt;
            }
        }
        const int P = (int)fc_parts.size();
        const int parts = (int)kv.size(), part_n = KVN / parts;
        fc_bytes = (size_t)(D / 32) * (KIN / 256) * QB;
        const size_t part_bytes = (size_t)(part_n / 32) * (D / 256) * QB;
        mgr = m;
        fc_app.clear();
        fc_app.reserve(P);
        for (int p = 0; p < P; p++) fc_app.push_back(m->create_app());
        kv_app = m->create_app();
        w = fc_app[0].create_bo_buffer<u8>(fc_bytes + parts * part_bytes);
        for (int p = 0; p < P; p++) {
            const auto& fp = fc_parts[p];
            reorder_slice(w.data() + fp.w_off, fc, D, KIN, fp.tap0 * (D / 256), fp.K / 256);
        }
        for (int p = 0; p < parts; p++) reorder_slice(w.data() + fc_bytes + p * part_bytes, kv[p], part_n, D, 0, D / 256);
        w.sync_to_device();
        return true;
    }

    /// k / v rows of positions [p0, p1) from their taps (tap(pos): bf16 [NTAP][D]); the array must hold the mm overlay
    /// defer_sync: leave ykv unsynced on device; caller must invoke sync_ykv() before reading row()
    void run(const qwen35_dflash2::drafter& df, const std::function<const uint16_t*(int pos)>& tap, int p0, int p1,
             bool defer_sync = false) {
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
        ykv_sync_n = 0;
        const int n = p1 - p0, groups = (n + 7) / 8;
        const int P = (int)fc_parts.size();
        prepare(n);
        tick("setup");
        const uint64_t full_mask = NTAP == 64 ? ~0ull : ((1ull << NTAP) - 1ull);
        if (packed_mask == full_mask && packed_p0 == p0 && packed_p1 == p1) {
            // pack_tap() packed and flushed them under the last layers
        } else {
            // the taps' 8-row groups packed while in cache (the rows past n stay as the last run left them: a
            // padding row's output is never read)
            for (int p = 0; p < P; p++) {
                const auto& fp = fc_parts[p];
                #pragma omp parallel num_threads(a::PACK_THREADS)
                {
                    std::vector<bf16> g((size_t)8 * fp.K);
                    #pragma omp for schedule(static)
                    for (int gi = 0; gi < groups; gi++) {
                        const int m = std::min(8, n - 8 * gi);
                        for (int r = 0; r < m; r++)
                            std::memcpy(g.data() + (size_t)r * fp.K, tap(p0 + 8 * gi + r) + (size_t)fp.tap0 * D, fp.K * sizeof(bf16));
                        if (m < 8) std::memset(g.data() + (size_t)m * fp.K, 0, (size_t)(8 - m) * fp.K * sizeof(bf16));
                        a::pack_group(xq.data() + fp.xq_off + (size_t)gi * a::x_bytes(8, fp.K), g.data(), fp.K);
                    }
                }
                xq.sync_range_to_device_exact(fp.xq_off, a::x_bytes((size_t)groups * 8, fp.K));
            }
        }
        packed_mask = 0;
        tick("tap pack");
        // QWEN35_NO_PRIME_OPT=1: keep scalar norm_pack and synchronous ykv invalidate
        static const bool no_prime_opt = std::getenv("QWEN35_NO_PRIME_OPT") != nullptr;
        const int d_loc = D;
        const uint32_t cap_loc = cap_rows;
        const bf16* yfc_ptr = yfc.data();
        uint8_t* hq_ptr = hq.data();
        const float* hw = df.hidden_norm_weights();
        // the hidden norm of 8-row groups [g0, g1) of yfc (summed across K-split parts) into hq
        auto norm_pack = [&](int g0, int g1) {
            if (!no_prime_opt && hw && (d_loc & 15) == 0) {
                const size_t gbytes = a::x_bytes(8, d_loc);
                const size_t part_stride = (size_t)cap_loc * d_loc;
                const int ntiles = d_loc / 8;
                #pragma omp parallel num_threads(a::PACK_THREADS)
                {
                    alignas(64) float row_stack[8192];
                    std::vector<float> row_heap;
                    float* row_f = row_stack;
                    if (d_loc > 8192) {
                        row_heap.resize((size_t)d_loc);
                        row_f = row_heap.data();
                    }
                    const __m512i hi_mask = _mm512_set1_epi32((int)0xFFFF0000u);
                    #pragma omp for schedule(static)
                    for (int gi = g0; gi < g1; gi++) {
                        const int m = std::min(8, n - 8 * gi);
                        uint8_t* gdst = hq_ptr + (size_t)gi * gbytes;
                        for (int r = 0; r < m; r++) {
                            const size_t roff = (size_t)(8 * gi + r) * d_loc;
                            __m512 sxx = _mm512_setzero_ps();
                            for (int i = 0; i < d_loc; i += 16) {
                                __m512 v = _mm512_castsi512_ps(_mm512_slli_epi32(
                                    _mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(yfc_ptr + roff + i))), 16));
                                for (int p = 1; p < P; p++) {
                                    __m512 vp = _mm512_castsi512_ps(_mm512_slli_epi32(
                                        _mm512_cvtepu16_epi32(_mm256_loadu_si256(
                                            (const __m256i*)(yfc_ptr + (size_t)p * part_stride + roff + i))),
                                        16));
                                    v = _mm512_add_ps(v, vp);
                                }
                                _mm512_storeu_ps(row_f + i, v);
                                sxx = _mm512_fmadd_ps(v, v, sxx);
                            }
                            const float inv = 1.0f / std::sqrt(_mm512_reduce_add_ps(sxx) / (float)d_loc + 1e-6f);
                            const __m512 vinv = _mm512_set1_ps(inv);
                            uint8_t* d = gdst + (size_t)r * 9;
                            for (int i = 0; i < d_loc; i += 16, d += 2 * a::TILE_BYTES) {
                                __m512 y = _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(row_f + i), vinv),
                                                         _mm512_loadu_ps(hw + i));
                                a::pack16u(_mm512_and_si512(_mm512_castps_si512(y), hi_mask), d, d + a::TILE_BYTES);
                            }
                        }
                        for (int r = m; r < 8; r++) {
                            uint8_t* d = gdst + (size_t)r * 9;
                            for (int kt = 0; kt < ntiles; kt++, d += a::TILE_BYTES) std::memset(d, 0, 9);
                        }
                    }
                }
            } else {
                #pragma omp parallel num_threads(a::PACK_THREADS)
                {
                    std::vector<float> f((size_t)8 * d_loc);
                    std::vector<bf16> g((size_t)8 * d_loc);
                    #pragma omp for schedule(static)
                    for (int gi = g0; gi < g1; gi++) {
                        const int m = std::min(8, n - 8 * gi);
                        const size_t base = (size_t)8 * gi * d_loc;
                        for (int i = 0; i < m * d_loc; i++) f[i] = (float)yfc_ptr[base + i];
                        for (int p = 1; p < P; p++) {
                            const bf16* yp = yfc_ptr + (size_t)p * cap_loc * d_loc + base;
                            for (int i = 0; i < m * d_loc; i++) f[i] += (float)yp[i];
                        }
                        df.hidden_norm(f.data(), m);
                        for (int i = 0; i < m * d_loc; i++) g[i] = bf16(f[i]);
                        if (m < 8) std::memset(g.data() + (size_t)m * d_loc, 0, (size_t)(8 - m) * d_loc * sizeof(bf16));
                        a::pack_group(hq_ptr + (size_t)gi * a::x_bytes(8, d_loc), g.data(), d_loc);
                    }
                }
            }
            hq.sync_range_to_device_exact(a::x_bytes((size_t)g0 * 8, d_loc), a::x_bytes((size_t)(g1 - g0) * 8, d_loc));
        };
        // QWEN35_NO_PRIME_PIPE=1: fc, the norm, then k / v, each over all rows
        static const bool no_pipe = std::getenv("QWEN35_NO_PRIME_PIPE") != nullptr;
        if (no_pipe || fc_chunk.empty() || n <= (int)a::ROUND_M) {
            const uint32_t R_cur = (uint32_t)(n + a::ROUND_M - 1) / a::ROUND_M * a::ROUND_M;
            if (app_rows != R_cur) {
                for (int p = 0; p < P; p++) {
                    const auto& fp = fc_parts[p];
                    a::gen_mm(fc_app[p].seq(), R_cur, fp.K, {{(uint32_t)D, (size_t)p * cap_rows * D}}, fp.w_off, 0, fp.xq_off, false, share);
                }
                a::gen_mm(kv_app.seq(), R_cur, D, {{(uint32_t)KVN, 0}}, fc_bytes, 0, 0, false, share);
                app_rows = R_cur;
            }
            for (int p = 0; p < P; p++) fc_app[p](yfc, xq, w);
            for (int p = 0; p < P; p++)
                yfc.sync_range_from_device_exact((size_t)p * cap_rows * D * sizeof(bf16), (size_t)n * D * sizeof(bf16));
            tick("fc");
            norm_pack(0, groups);
            tick("norm pack");
            kv_app(ykv, hq, w);
        } else {
            // per 512-row chunk: fc of every chunk (all K parts) queued; a chunk's norm on the host while the array
            // runs the next chunk's fc or the previous chunk's k / v, then its k / v queued
            const int R = (int)a::ROUND_M, nch = (n + R - 1) / R;
            std::vector<run_t> fc_runs, kv_runs;
            fc_runs.reserve((size_t)nch * P);
            kv_runs.reserve((size_t)nch);
            for (int c = 0; c < nch; c++) {
                for (int p = 0; p < P; p++) {
                    fc_runs.push_back(fc_chunk[(size_t)c * P + p].create_run(yfc, xq, w));
                    fc_runs.back().start();
                }
            }
            for (int c = 0; c < nch; c++) {
                const int r0 = c * R, r1 = std::min(n, r0 + R);
                for (int p = 0; p < P; p++) {
                    flm::npu::wait_for_completion(fc_runs[(size_t)c * P + p], "prime_fc");
                    yfc.sync_range_from_device_exact(((size_t)p * cap_rows + r0) * D * sizeof(bf16),
                                                     (size_t)(r1 - r0) * D * sizeof(bf16));
                }
                norm_pack(r0 / 8, (r1 + 7) / 8);
                kv_runs.push_back(kv_chunk[c].create_run(ykv, hq, w));
                kv_runs.back().start();
            }
            tick("fc + norm pack");
            for (auto& r : kv_runs) flm::npu::wait_for_completion(r, "prime_kv");
        }
        if (defer_sync && !no_prime_opt) {
            ykv_sync_n = n;
        } else {
            ykv.sync_range_from_device_exact(0, (size_t)n * KVN * sizeof(bf16));
        }
        tick("kv");
        lo = p0;
        hi = p1;
    }

    /// flush a deferred ykv invalidate (run under lm_head_start)
    void sync_ykv() {
        if (ykv_sync_n > 0) {
            ykv.sync_range_from_device_exact(0, (size_t)ykv_sync_n * KVN * sizeof(bf16));
            ykv_sync_n = 0;
        }
    }

    /// prepare xq for chunked pack_tap_groups() of positions [p0, p1)
    void pack_tap_begin(int p0, int p1) {
        if (packed_p0 != p0 || packed_p1 != p1) packed_mask = 0;
        packed_p0 = p0;
        packed_p1 = p1;
        prepare(p1 - p0);
    }

    /// pack 8-row groups [g0, g1) of tap k (src: bf16 rows [p1 - p0][D]) into xq and the tap ring; flushes [g0, g1)
    /// of xq immediately when k completes its fc_part; last == true marks tap k complete in packed_mask
    void pack_tap_groups(int k, const bf16* src, int p0, int p1, int g0, int g1, bool last,
                         const std::function<uint16_t*(int pos)>& ring) {
        namespace a = qwen3_5vl_acc16;
        const fc_part* fp_ptr = nullptr;
        for (const auto& fp : fc_parts) {
            if (k >= fp.tap0 && k < fp.tap0 + fp.ntaps) { fp_ptr = &fp; break; }
        }
        if (!fp_ptr) return;
        const fc_part& fp = *fp_ptr;
        const int n = p1 - p0;
        const int k_local = k - fp.tap0;
        if (g1 > g0) {
            #pragma omp parallel num_threads(a::PACK_THREADS)
            {
                std::vector<bf16> g((size_t)8 * D);
                #pragma omp for schedule(static)
                for (int gi = g0; gi < g1; gi++) {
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
                    a::pack_group(xq.data() + fp.xq_off + (size_t)gi * a::x_bytes(8, fp.K) + (size_t)k_local * a::x_bytes(8, D), x, D);
                }
            }
            const uint64_t pmask = (fp.ntaps == 64 ? ~0ull : ((1ull << fp.ntaps) - 1ull)) << fp.tap0;
            if (((packed_mask | (1ull << k)) & pmask) == pmask) {
                const size_t gbytes = a::x_bytes(8, fp.K);
                xq.sync_range_to_device_exact(fp.xq_off + (size_t)g0 * gbytes, (size_t)(g1 - g0) * gbytes);
            }
        }
        if (last) packed_mask |= 1ull << k;
    }

    /// tap k of positions [p0, p1) (src: bf16 rows [p1 - p0][D]) into xq's part slice of each 8-row group, and into
    /// the tap ring (ring(pos): its [NTAP][D] row), while the array runs the next layers; run() of [p0, p1) skips its
    /// tap pack once all NTAP taps are packed
    void pack_tap(int k, const bf16* src, int p0, int p1, const std::function<uint16_t*(int pos)>& ring) {
        pack_tap_begin(p0, p1);
        const int n = p1 - p0, groups = (n + 7) / 8;
        pack_tap_groups(k, src, p0, p1, 0, groups, true, ring);
    }

    const uint16_t* row(int pos) const { return reinterpret_cast<const uint16_t*>(ykv.data()) + (size_t)(pos - lo) * KVN; }

private:
    using run_t = decltype(std::declval<npu_app&>().create_run(std::declval<buffer<bf16>&>(), std::declval<buffer<u8>&>(),
                                                               std::declval<buffer<u8>&>()));
    npu_app_manager* mgr = nullptr;
    std::vector<npu_app> fc_chunk, kv_chunk;     // per 512-row chunk (fc_chunk: [chunk * P + p], kv_chunk: [chunk])
    int packed_p0 = -1, packed_p1 = -1;
    uint64_t packed_mask = 0;   // taps pack_tap() packed into xq for [packed_p0, packed_p1)
    int ykv_sync_n = 0;

    /// grow-only sequences and buffers for up to n rows (padded to whole rounds)
    void prepare(int n) {
        namespace a = qwen3_5vl_acc16;
        const uint32_t R = (uint32_t)(n + a::ROUND_M - 1) / a::ROUND_M * a::ROUND_M;
        if (R <= cap_rows) return;
        const int P = (int)fc_parts.size();
        size_t xoff = 0;
        for (auto& fp : fc_parts) {
            fp.xq_off = xoff;
            xoff += a::x_bytes(R, fp.K);
        }
        xq = fc_app[0].create_bo_buffer<u8>(xoff);
        hq = fc_app[0].create_bo_buffer<u8>(a::x_bytes(R, D));
        yfc = fc_app[0].create_bo_buffer<bf16>((size_t)P * R * D);
        ykv = fc_app[0].create_bo_buffer<bf16>((size_t)R * KVN);
        // zero padding rows; NPU outputs flushed so no dirty zero-fill lines are evicted over them later
        std::memset(xq.data(), 0, xq.size());
        std::memset(hq.data(), 0, hq.size());
        xq.sync_to_device(); hq.sync_to_device(); yfc.sync_to_device(); ykv.sync_to_device();
        // per 512-row chunk c: x / y rows 512 c ..
        const uint32_t nchunks = R / a::ROUND_M;
        while (kv_chunk.size() < nchunks) kv_chunk.push_back(mgr->create_app());
        while (fc_chunk.size() < nchunks * (uint32_t)P) fc_chunk.push_back(mgr->create_app());
        for (uint32_t c = 0; c < nchunks; c++) {
            const size_t r0 = (size_t)c * a::ROUND_M;
            for (int p = 0; p < P; p++) {
                const auto& fp = fc_parts[p];
                a::gen_mm(fc_chunk[(size_t)c * P + p].seq(), a::ROUND_M, fp.K,
                          {{(uint32_t)D, ((size_t)p * R + r0) * D}}, fp.w_off, 0,
                          fp.xq_off + a::x_bytes(r0, fp.K), false, share);
            }
            a::gen_mm(kv_chunk[c].seq(), a::ROUND_M, D, {{(uint32_t)KVN, r0 * KVN}}, fc_bytes, 0, a::x_bytes(r0, D), false, share);
        }
        cap_rows = R;
        app_rows = 0;
        packed_mask = 0;
    }

    // [N/32][K_total/256] blocks, column slice [c0, c0 + cbs) -> per pair of row blocks, per k slice the pair's two blocks
    static void reorder_slice(uint8_t* dst, const uint8_t* src, int N, int K_total, int c0, int cbs) {
        const int cbs_tot = K_total / 256, rbs = N / 32;
        size_t o = 0;
        for (int r = 0; r < rbs; r += 2)
            for (int c = 0; c < cbs; c++)
                for (int i = 0; i < 2; i++, o += QB)
                    std::memcpy(dst + o, src + ((size_t)(r + i) * cbs_tot + (c0 + c)) * QB, QB);
    }
};
