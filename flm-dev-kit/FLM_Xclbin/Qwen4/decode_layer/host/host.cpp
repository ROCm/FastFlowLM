// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.
//
// Stand-alone tests of the Qwen4-35B-A3B decode overlay's stream cores (kernel/decode_core.cc) and hub.
//   run.exe sink [channels] [units] [tasks] [iters]   shim -> core stream bandwidth
//   run.exe gemv4 | gemv8 [channels] [groups] [nc] [nb] [tasks] [iters]   Q4_K / Q8_0 GEMV vs an fp64 reference, and its speed
//   run.exe dot [channels] [rows] [n] [hilo] [tasks] [iters]   bf16 rows times x (bf16, or hi + lo) vs an fp64 reference
//   run.exe moe [iters]   router + top-k + the 8 chosen experts of one layer (synthetic weights) vs an fp64 reference
//   run.exe route [units] [iters] [debug] [rounds]   the hub points the 16 streams (probe)
// Channel c is shim MM2S (c / 8) of column c % 8, feeding core (c % 8, 3 + c / 8); channel 8 (core (0, 4), under the
// hub) runs the top-k.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <thread>
#include <vector>
#include <immintrin.h>

#include "typedef.hpp"
#include "npu_utils/npu_utils.hpp"

static constexpr int UNIT = 4736, X_OFF = 128, Y_UNIT = 96;
static constexpr npu_tiles IT[8] = {IT0, IT1, IT2, IT3, IT4, IT5, IT6, IT7};

// A run that does not complete leaves cores stalled; tearing its hw context down right away can wedge amdxdna
// (processes in D state until a reboot). On a timeout: mark the device suspect, keep the context alive past the
// driver's 60 s job timeout so its own reset path runs first, then let the caller exit.
static ert_cmd_state wait_run(xrt::run& run, int ms) {
    ert_cmd_state st = ERT_CMD_STATE_TIMEOUT;
    try { st = run.wait(std::chrono::milliseconds(ms)); } catch (const std::exception& e) { std::printf("wait: %s\n", e.what()); }
    if (st != ERT_CMD_STATE_COMPLETED) {
        if (FILE* f = fopen((std::string(getenv("HOME") ? getenv("HOME") : "/tmp") + "/.npu_suspect").c_str(), "w")) {
            std::fprintf(f, "run state %d\n", (int)st);
            fclose(f);
        }
        std::printf("RUN DID NOT COMPLETE (state %d): holding the context 90 s for the driver timeout, then exiting\n", (int)st);
        std::fflush(stdout);
        std::this_thread::sleep_for(std::chrono::seconds(90));
        try { st = run.wait(std::chrono::milliseconds(1)); } catch (...) {}
        std::printf("after hold: state %d\n", (int)st);
    }
    return st;
}

static float bf2f(uint16_t v) { uint32_t u = (uint32_t)v << 16; float f; memcpy(&f, &u, 4); return f; }
static uint16_t f2bf(float f) { uint32_t u; memcpy(&u, &f, 4); u += 0x7FFF + ((u >> 16) & 1); return (uint16_t)(u >> 16); }

// w[row][col] of one Q4_K block in q4k_to_npu order: w = q S sc + M mn
static void ref_block(float* w, const uint8_t* b) {
    for (int H = 0; H < 2; H++)
        for (int par = 0; par < 2; par++) {
            const int hp = 2 * H + par;
            for (int r = 0; r < 8; r++) {
                const int row = 16 * H + 2 * r + par;
                uint16_t Sv, Mv;
                memcpy(&Sv, b + 4608 + hp * 16 + 2 * r, 2);
                memcpy(&Mv, b + 4672 + hp * 16 + 2 * r, 2);
                const float S = bf2f(Sv), M = bf2f(Mv);
                for (int kt = 0; kt < 32; kt++)
                    for (int k = 0; k < 8; k++) {
                        const int g = kt / 4, i = r * 8 + k;
                        const uint8_t byte = b[512 + 2048 * H + 1024 * par + 32 * kt + i / 2];
                        const int q = (i & 1) ? byte >> 4 : byte & 15;
                        w[row * 256 + 8 * kt + k] = q * (S * b[hp * 64 + g * 8 + r]) + M * b[256 + hp * 64 + g * 8 + r];
                    }
            }
        }
}

// hub core (kernel/hub.cc, iron/decode_aie.py)
static const npu_tiles HUB = get_tile(5, 0);
static constexpr uint32_t HUB_ARGS = 0x8200, HUB_START_LOCK = 0x1F000 + 16 * 10, SHIM_BD = 4, BASE_BD = 15;

// The hub picks the streams: every channel holds two sink tasks (A, B: different bytes); the hub points the 16
// channels at A or B (its extra offset) and pushes them. run.exe route [units] [iters]
static int route(int n, int iters, int dbg, int R) {
    const int C = getenv("DEC_ROWS") && atoi(getenv("DEC_ROWS")) == 1 ? 8 : 16;   // 8: the debug build, hub trace on
    const bool tr_on = C == 8;
    const int trw = getenv("TRW") ? atoi(getenv("TRW")) : 32;   // trace words; with TRW set, wait on the trace only
    const size_t task = (size_t)(1 + n) * UNIT, stride = 2 * task;
    xrt::device dev(0);
    npu_xclbin_manager mgr(npu_device::device_npu2, &dev, false);
    npu_app_manager* am = mgr.register_xclbin("build/xclbins/decode.xclbin");
    npu_app apps[2] = {am->create_app(), am->create_app()};
    buffer<uint8_t> in = apps[0].create_bo_buffer<uint8_t>(16 * stride);
    buffer<float> out = apps[0].create_bo_buffer<float>(16 * R * Y_UNIT);
    buffer<uint32_t> tr = apps[0].create_bo_buffer<uint32_t>(64);
    // ABS=1: the right data sits in another BO that is no run argument; the hub gets its device address
    const bool abs_mode = getenv("ABS") && atoi(getenv("ABS"));
    // CROSS=1: other is a 2040 MB BO (XRT sizes are int32) whose tasks sit across a 4 GB boundary of the device address
    const bool cross = getenv("CROSS") != nullptr;
    std::vector<buffer<uint8_t>> spare;
    buffer<uint8_t> other = apps[0].create_bo_buffer<uint8_t>(cross ? (size_t)2040 << 20 : 16 * stride);
    size_t shift = 0;
    for (int t = 0; cross; t++) {
        const uint64_t dev = other.bo().address() + 0x80000000ull, next = (dev + 0xFFFFFFFFull) & ~0xFFFFFFFFull;
        if (next - dev > 8 * stride && next - dev + 8 * stride < ((size_t)2040 << 20)) {
            shift = next - dev - 8 * stride + 4096;
            std::printf("other dev 0x%llx, shift %zu, boundary in task %zu\n", (unsigned long long)dev, shift, (size_t)(next - dev - shift) / stride);
            break;
        }
        if (t == 4) { std::printf("no crossing BO\n"); return 3; }
        spare.push_back(other);
        other = apps[0].create_bo_buffer<uint8_t>((size_t)2040 << 20);
    }
    for (int c = 0; c < 16; c++)
        for (int v = 0; v < 2; v++) {
            uint8_t* p = in.data() + c * stride + v * task;
            memset(p, 0, UNIT);
            ((int*)p)[0] = 1; ((int*)p)[1] = n;
            for (int i = 1; i <= n; i++) p[(size_t)i * UNIT] = (uint8_t)(i * (v + 1) + c);
        }
    const bool abs_in = getenv("ABSIN") != nullptr;   // ABS=1 ABSIN=1: absolute address of the run-argument BO itself
    if (abs_mode && !abs_in) {
        memcpy(other.data() + shift, in.data(), 16 * stride);
        memset(in.data(), 0, 16 * stride);
        other.sync_to_device();   // whole BO: slow for CROSS, fine for a probe
    }
    in.sync_to_device();
    const uint64_t oa = (abs_in ? in.bo().address() : other.bo().address()) + shift + (getenv("AOFF") ? strtoull(getenv("AOFF"), nullptr, 0) : 0);
    std::printf("in BO at 0x%llx, other at 0x%llx\n", (unsigned long long)in.bo().address(), (unsigned long long)other.bo().address());
    if (abs_mode) std::printf("other BO at 0x%llx\n", (unsigned long long)oa);
    for (int v = 0; v < 2; v++) {
        npu_sequence* seq = apps[v].seq();
        seq->clear_cmds();
        if (tr_on) seq->npu_dma_memcpy_nd(4, 2, S2MM, IT0, npu_bd_id(6), it_channel_1, {0, 0, 0, 0}, {1, 1, 1, (uint32_t)trw}, {0, 0, 0, 1});
        // the hub reads the buffer address from this BD once (never started)
        seq->npu_dma_memcpy_nd(1, 0, MM2S, IT0, npu_bd_id(BASE_BD), it_channel_0, {0, 0, 0, 0}, {1, 1, 1, 1}, {0, 0, 0, 1}, -1, 0, false, normal_cache, 15, false);
        for (int c = 0; c < C; c++) {
            const int col = c % 8, r = c / 8;
            const npu_it_channel ch = r ? it_channel_1 : it_channel_0;
            // the BD the hub patches: written here (address = the buffer), not started; in mode 0 it points at the
            // other variant, so only the hub's patch gives the right sums
            seq->npu_dma_memcpy_nd(1, 0, MM2S, IT[col], npu_bd_id(SHIM_BD + r), ch, {0, 0, 0, (uint32_t)(c * stride + (dbg ? v : 1 - v) * task)}, {1, 1, 1, (uint32_t)task}, {0, 0, 0, 1},
                                   -1, 0, false, normal_cache, 15, false);
            if (getenv("SEQABS")) {   // the sequence itself points the BD at an absolute address (raw register writes) and pushes it
                const uint64_t a = oa + c * stride + v * task;
                const uint32_t bda = 0x1D000u + (SHIM_BD + r) * 0x20u;
                seq->rtp_write(IT[col], bda + 4, (uint32_t)a);
                seq->npu_maskwrite(IT[col], bda + 8, (uint32_t)(a >> 32) & 0xFFFFu, 0xFFFFu);
                seq->rtp_write(IT[col], r ? 0x1D21Cu : 0x1D214u, SHIM_BD + r);
            }
            seq->npu_dma_memcpy_nd(4, 1, S2MM, IT[col], npu_bd_id(2 + r), ch, {0, 0, 0, (uint32_t)(c * R * Y_UNIT)}, {1, 1, (uint32_t)R, (uint32_t)Y_UNIT}, {0, 0, (uint32_t)Y_UNIT, 1});
        }
        seq->npu_maskwrite(HUB, 0x32038, 1, 1);
        seq->rtp_write(HUB, HUB_ARGS + 0, (uint32_t)task);
        seq->rtp_write(HUB, HUB_ARGS + 4, (uint32_t)stride);
        seq->rtp_write(HUB, HUB_ARGS + 8, (uint32_t)(v * task));
        seq->rtp_write(HUB, HUB_ARGS + 12, (uint32_t)dbg);
        seq->rtp_write(HUB, HUB_ARGS + 16, (uint32_t)tr_on);
        seq->rtp_write(HUB, HUB_ARGS + 20, getenv("SEQABS") ? 0u : (uint32_t)C);
        seq->rtp_write(HUB, HUB_ARGS + 24, (uint32_t)R);
        seq->rtp_write(HUB, HUB_ARGS + 28, (uint32_t)abs_mode);
        seq->rtp_write(HUB, HUB_ARGS + 32, (uint32_t)oa);
        seq->rtp_write(HUB, HUB_ARGS + 36, (uint32_t)(oa >> 32));
        seq->rtp_write(HUB, HUB_START_LOCK, 1);
        if (getenv("TRW")) seq->npu_dma_wait(IT0, S2MM, it_channel_1);
        else for (int c = 0; c < C; c++) seq->npu_dma_wait(IT[c % 8], S2MM, c / 8 ? it_channel_1 : it_channel_0);
        seq->cmds2seq();
    }
    bool ok = true;
    double us[2] = {};
    for (int it = 0; it < iters; it++)
        for (int v = 0; v < 2; v++) {
            for (int i = 0; i < 16 * R * Y_UNIT; i++) out.data()[i] = -1.0f;
            out.sync_to_device();
            const auto t0 = std::chrono::steady_clock::now();
            if (tr_on) {
                for (int i = 0; i < 64; i++) tr.data()[i] = 0xFFFFFFFF;
                tr.sync_to_device();
                xrt::run run = apps[v].create_run(in, out, tr);
                run.start();
                ert_cmd_state st = ERT_CMD_STATE_TIMEOUT;
                st = wait_run(run, 3000);
                tr.sync_from_device();
                std::printf("run state %d, trace:", (int)st);
                for (int i = 0; i < 32 && tr.data()[i] != 0xFFFFFFFF; i++) std::printf(" %x", tr.data()[i]);
                std::printf("\n");
                if (st != ERT_CMD_STATE_COMPLETED) return 2;
            } else if (getenv("ABSARG")) {
                apps[v](in, out, other);
            } else {
                apps[v](in, out);
            }
            us[v] += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
            out.sync_from_device();
            for (int c = 0; c < C; c++) {
                unsigned sum = 0;
                for (int i = 1; i <= n; i++) sum += (uint8_t)(i * (v + 1) + c);
                for (int q = 0; q < R; q++) {
                const float* y = out.data() + (c * R + q) * Y_UNIT;
                const int32_t* yi = (const int32_t*)y;
                if (yi[0] != n || (unsigned)yi[1] != sum) {
                    if (ok || getenv("ALLF")) std::printf("iter %d variant %d ch %d: %d %d (want %d %u)\n", it, v, c, yi[0], yi[1], n, sum);
                    ok = false;
                }
                }
            }
        }
    const double bytes = (double)C * R * task;
    std::printf("route n=%d: A %.1f us, B %.1f us per run (%.2f GB/s), check %s\n", n, us[0] / iters, us[1] / iters,
                bytes / (us[1] / iters) / 1e3, ok ? "OK" : "FAIL");
    return ok ? 0 : 1;
}

static uint64_t sm_state = 0x9E3779B97F4A7C15ull;
static uint64_t splitmix() {
    uint64_t z = (sm_state += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}
static double urand() { return (splitmix() >> 11) * (1.0 / 9007199254740992.0); }
static double nrand() { return std::sqrt(-2 * std::log(urand() + 1e-300)) * std::cos(6.283185307179586 * urand()); }

// random Q4_K blocks: 6-bit scales / mins, S in [2e-4, 4e-4], M in [-1e-3, 0]
static void fill_q4k(uint8_t* p, size_t blocks) {
    for (size_t b = 0; b < blocks; b++) {
        uint8_t* blk = p + b * UNIT;
        for (int i = 0; i < UNIT; i += 8) { const uint64_t v = splitmix(); memcpy(blk + i, &v, 8); }
        for (int i = 0; i < 512; i++) blk[i] &= 63;
        for (int i = 0; i < 32; i++) {
            const uint16_t s = f2bf((float)(2e-4 * (1 + urand()))), m = f2bf((float)(-1e-3 * urand()));
            memcpy(blk + 4608 + 2 * i, &s, 2);
            memcpy(blk + 4672 + 2 * i, &m, 2);
        }
    }
}

// random Q8_0 half blocks (q8_to_npu order): d in [1e-3, 2e-3] (bf16), q in [-127, 127], padding 0
static void fill_q8(uint8_t* p, size_t blocks) {
    for (size_t b = 0; b < blocks; b++) {
        uint8_t* blk = p + b * UNIT;
        for (int i = 0; i < 128; i++) { const uint16_t d = f2bf((float)(1e-3 * (1 + urand()))); memcpy(blk + 2 * i, &d, 2); }
        for (int i = 256; i < 4352; i += 8) {
            const uint64_t v = splitmix();
            for (int k = 0; k < 8; k++) { const int q = (int)((v >> (8 * k)) & 255) - 128; blk[i + k] = (uint8_t)(int8_t)(q < -127 ? -127 : q); }
        }
        memset(blk + 4352, 0, UNIT - 4352);
    }
}

// w[row][col] of one Q8_0 half block (16 x 256): d[g][row] q[hp][kt][r][k], row 8 hp + r, column 8 kt + k, g = kt / 4
static void ref_block_q8(float* w, const uint8_t* b) {
    for (int hp = 0; hp < 2; hp++)
        for (int kt = 0; kt < 32; kt++)
            for (int r = 0; r < 8; r++) {
                uint16_t dv;
                memcpy(&dv, b + 2 * (16 * (kt / 4) + 8 * hp + r), 2);
                for (int k = 0; k < 8; k++) w[(8 * hp + r) * 256 + 8 * kt + k] = bf2f(dv) * (int8_t)b[256 + 2048 * hp + 64 * kt + 8 * r + k];
            }
}

// One group of a GEMV task (nb row units over nc column blocks, the weights as [cb][nb]) times x: out[rows * nb],
// row rows b + i of the group = row i of unit b
static void ref_group(double* out, const uint8_t* w, int nc, int nb, bool q4, const float* x) {
    const int rows = q4 ? 32 : 16;
    std::vector<float> wb(32 * 256);
    for (int i = 0; i < rows * nb; i++) out[i] = 0;
    for (int cb = 0; cb < nc; cb++)
        for (int b = 0; b < nb; b++) {
            if (q4) ref_block(wb.data(), w + ((size_t)cb * nb + b) * UNIT);
            else ref_block_q8(wb.data(), w + ((size_t)cb * nb + b) * UNIT);
            for (int row = 0; row < rows; row++) {
                double s = 0;
                for (int col = 0; col < 256; col++) s += (double)wb[row * 256 + col] * x[cb * 256 + col];
                out[rows * b + row] += s;
            }
        }
}

static npu_app open_app(xrt::device& dev, npu_xclbin_manager*& mgr) {
    mgr = new npu_xclbin_manager(npu_device::device_npu2, &dev, false);
    return mgr->register_xclbin("build/xclbins/decode.xclbin")->create_app();
}

// Per channel T tasks, each a header unit (+ x) and its weight units; the sequence issues every channel's tasks at
// once (one MM2S BD for all T tasks of a channel, one S2MM for their y units). Checks y against an fp64 reference.
//   run.exe gemv4 | gemv8 [channels] [groups] [nc] [nb] [tasks] [iters]   OP_GEMV_Q4K / OP_GEMV_Q8
//   run.exe dot [channels] [rows] [n] [hilo] [tasks] [iters]               OP_DOT
//   run.exe sink [channels] [units] [tasks] [iters]                         stream bandwidth (OP 1: the core's sink)
static int stream_test(const std::string& mode, int argc, char** argv) {
    auto arg = [&](int i, int d) { return argc > i ? std::atoi(argv[i]) : d; };
    const bool q4 = mode == "gemv4", q8 = mode == "gemv8", dot = mode == "dot", gemv = q4 || q8;
    const int C = arg(2, 16);
    int G = 0, nc = 0, nb = 0, nd = 0, n = 0, hilo = 0, T, iters;
    int x_units, task_units, y_units;
    if (gemv) {
        G = arg(3, 4); nc = arg(4, 8); nb = arg(5, q4 ? 2 : 4); T = arg(6, 1); iters = arg(7, 20);
        if (nc > 16 || nb < 1 || nb > (q4 ? 3 : 6)) { std::printf("nc <= 16, nb 1..%d\n", q4 ? 3 : 6); return 3; }
        x_units = (X_OFF + nc * 512 + UNIT - 1) / UNIT;
        task_units = x_units + G * nc * nb;
        y_units = G;
    } else if (dot) {
        nd = arg(3, 16); n = arg(4, 2048); hilo = arg(5, 1); T = arg(6, 1); iters = arg(7, 20);
        if (n % 64 || n > 2304) { std::printf("n a multiple of 64, <= 2304\n"); return 3; }
        x_units = (X_OFF + (hilo ? 4 : 2) * n + UNIT - 1) / UNIT;
        task_units = x_units + nd;
        y_units = (nd + Y_UNIT - 1) / Y_UNIT;
    } else {
        n = arg(3, 2000); T = arg(4, 1); iters = arg(5, 20);
        x_units = 1; task_units = 1 + n; y_units = 1;
    }
    const size_t ch_bytes = (size_t)T * task_units * UNIT;
    // PK (gemv8, T 1): the weights as packed Q8_0 half blocks (header word 0 | 0x100). PK=1: read from their padded
    // units by a strided BD (the engine's way); PK=2: from a host-packed copy, linear
    const int PK = q8 && T == 1 && getenv("PK") ? atoi(getenv("PK")) : 0;
    const size_t nblk = (size_t)G * nc * nb;
    const size_t pk_units = (nblk * 4352 + UNIT - 1) / UNIT, pk_ch = (pk_units + 2) * UNIT;

    xrt::device dev(0);
    npu_xclbin_manager* mgr;
    npu_app app = open_app(dev, mgr);
    buffer<uint8_t> in = app.create_bo_buffer<uint8_t>(ch_bytes * C + (PK ? pk_ch * C : 0));
    buffer<float> out = app.create_bo_buffer<float>((size_t)C * T * y_units * Y_UNIT);

    std::vector<float> xf((size_t)C * T * std::max(nc * 256, n));   // the x the reference uses
    for (int c = 0; c < C; c++)
        for (int t = 0; t < T; t++) {
            uint8_t* p = in.data() + c * ch_bytes + (size_t)t * task_units * UNIT;
            memset(p, 0, (size_t)x_units * UNIT);
            int* h = (int*)p;
            float* xr = xf.data() + ((size_t)c * T + t) * std::max(nc * 256, n);
            uint8_t* w = p + (size_t)x_units * UNIT;
            if (gemv) {
                h[0] = q4 ? 2 : 8; h[1] = G; h[2] = nc; h[3] = nb;
                uint16_t* x = (uint16_t*)(p + X_OFF);
                for (int i = 0; i < nc * 256; i++) { x[i] = f2bf((float)nrand()); xr[i] = bf2f(x[i]); }
                if (q4) fill_q4k(w, (size_t)G * nc * nb);
                else fill_q8(w, (size_t)G * nc * nb);
                if (PK) h[0] |= 0x100;
                if (PK == 2)
                    for (size_t i = 0; i < nblk; i++) memcpy(in.data() + ch_bytes * C + c * pk_ch + i * 4352, w + i * UNIT, 4352);
            } else if (dot) {
                h[0] = 4; h[1] = nd; h[2] = n; h[3] = hilo;
                uint16_t* x = (uint16_t*)(p + X_OFF);
                for (int i = 0; i < n; i++) {
                    const float v = (float)nrand();
                    x[i] = f2bf(v);
                    if (hilo) x[n + i] = f2bf(v - bf2f(x[i]));
                    xr[i] = hilo ? bf2f(x[i]) + bf2f(x[n + i]) : bf2f(x[i]);
                }
                for (int r = 0; r < nd; r++) {
                    uint16_t* row = (uint16_t*)(w + (size_t)r * UNIT);
                    memset(row, 0, UNIT);
                    for (int i = 0; i < n; i++) row[i] = f2bf((float)(0.02 * nrand()));
                }
            } else {
                h[0] = 1; h[1] = n;
                for (int i = 1; i <= n; i++) p[(size_t)i * UNIT] = (uint8_t)(i + c);
            }
        }
    in.sync_to_device();
    for (size_t i = 0; i < out.size(); i++) out.data()[i] = -1.0f;
    out.sync_to_device();

    npu_sequence* seq = app.seq();
    seq->clear_cmds();
    for (int c = 0; c < C; c++) {
        const int col = c % 8, r = c / 8;
        const npu_it_channel ch = r ? it_channel_1 : it_channel_0;
        seq->npu_dma_memcpy_nd(4, 1, S2MM, IT[col], npu_bd_id(2 + r), ch, {0, 0, 0, (uint32_t)((size_t)c * T * y_units * Y_UNIT)},
                               {1, 1, 1, (uint32_t)(T * y_units * Y_UNIT)}, {0, 0, 0, 1});
        if (!PK) {
            seq->npu_dma_memcpy_nd(1, 0, MM2S, IT[col], npu_bd_id(r), ch, {0, 0, 0, (uint32_t)(c * ch_bytes)}, {1, 1, 1, (uint32_t)ch_bytes}, {0, 0, 0, 1});
            continue;
        }
        const uint32_t hx = (uint32_t)(x_units * UNIT), pk_words = (uint32_t)(pk_units * UNIT / 4), wbd = 4 + r;
        seq->npu_dma_memcpy_nd(1, 0, MM2S, IT[col], npu_bd_id(r), ch, {0, 0, 0, (uint32_t)(c * ch_bytes)}, {1, 1, 1, hx}, {0, 0, 0, 1});
        if (PK == 2)
            seq->npu_dma_memcpy_nd(1, 0, MM2S, IT[col], npu_bd_id(wbd), ch, {0, 0, 0, (uint32_t)(ch_bytes * C + c * pk_ch)},
                                   {1, 1, 1, pk_words * 4}, {0, 0, 0, 1});
        else {
            seq->npu_dma_memcpy_nd(1, 0, MM2S, IT[col], npu_bd_id(wbd), ch, {0, 0, 0, (uint32_t)(c * ch_bytes) + hx}, {1, 2, 2, 2176},
                                   {0, (uint32_t)UNIT, 2176, 1}, -1, 0, false, normal_cache, 15, false);
            seq->npu_maskwrite(IT[col], 0x1D000 + 0x20 * wbd, pk_words, 0xFFFFFFFF);
            seq->npu_maskwrite(IT[col], r ? 0x1D21C : 0x1D214, wbd, 0xFFFFFFFF);
        }
    }
    for (int c = 0; c < C; c++) seq->npu_dma_wait(IT[c % 8], S2MM, c / 8 ? it_channel_1 : it_channel_0);
    seq->cmds2seq();

    // first run alone, with a timeout: a kernel bug stalls the cores
    {
        xrt::run run = app.create_run(in, out);
        run.start();
        if (wait_run(run, 5000) != ERT_CMD_STATE_COMPLETED) return 2;
    }
    // REUSE=1: one prebuilt run, restarted (the engine's way)
    const bool reuse = getenv("REUSE") && atoi(getenv("REUSE"));
    xrt::run pre = app.create_run(in, out);
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; i++) {
        if (reuse) { pre.start(); pre.wait(); }
        else app(in, out);
    }
    const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / std::max(iters, 1);
    out.sync_from_device();
    const double bytes = (double)ch_bytes * C;
    std::printf("%s C=%d task_units=%d T=%d: %.1f us/run, %.2f GB/s (%.2f GB/s per channel)\n", mode.c_str(), C, task_units, T, us,
                bytes / us / 1e3, bytes / us / 1e3 / C);
    // LAT=1: a prebuilt run's latency split into start() and the wait, the wait as run.wait() or as a spin on run.state()
    if (getenv("LAT") && atoi(getenv("LAT"))) {
        using clk = std::chrono::steady_clock;
        auto us_of = [](clk::duration d) { return std::chrono::duration<double, std::micro>(d).count(); };
        auto pct = [](std::vector<double> v, double p) { std::sort(v.begin(), v.end()); return v[(size_t)(p * (v.size() - 1))]; };
        for (int spin = 0; spin < 2; spin++) {
            std::vector<double> ts, tw, tt;
            for (int i = 0; i < iters; i++) {
                const auto t0 = clk::now();
                pre.start();
                const auto t1 = clk::now();
                if (spin) { while (pre.state() != ERT_CMD_STATE_COMPLETED) {} }
                else pre.wait();
                const auto t2 = clk::now();
                ts.push_back(us_of(t1 - t0)); tw.push_back(us_of(t2 - t1)); tt.push_back(us_of(t2 - t0));
            }
            std::printf("lat %s: start p50 %.1f p90 %.1f | wait p50 %.1f p90 %.1f | total p10 %.1f p50 %.1f p90 %.1f us\n", spin ? "spin" : "wait",
                        pct(ts, 0.5), pct(ts, 0.9), pct(tw, 0.5), pct(tw, 0.9), pct(tt, 0.1), pct(tt, 0.5), pct(tt, 0.9));
        }
        // K runs queued back to back, one wait at the end: the device's cost per command without the completion round trip
        for (int K : {1, 2, 4, 8}) {
            std::vector<xrt::run> rs;
            for (int k = 0; k < K; k++) rs.push_back(app.create_run(in, out));
            std::vector<double> tt;
            for (int i = 0; i < iters / 4; i++) {
                const auto t0 = clk::now();
                for (auto& r : rs) r.start();
                for (auto& r : rs) r.wait();
                tt.push_back(us_of(clk::now() - t0));
            }
            std::printf("lat queue K=%d: total p50 %.1f us, %.1f us per run\n", K, pct(tt, 0.5), pct(tt, 0.5) / K);
        }
    }

    if (!gemv && !dot) {
        bool ok = true;
        for (int c = 0; c < C; c++)
            for (int t = 0; t < T; t++) {
                const int32_t* yi = (const int32_t*)(out.data() + ((size_t)c * T + t) * Y_UNIT);
                unsigned sum = 0;
                for (int i = 1; i <= n; i++) sum += (uint8_t)(i + c);
                if (yi[0] != n || (unsigned)yi[1] != sum) { ok = false; std::printf("ch %d task %d: %d %d (want %d %u)\n", c, t, yi[0], yi[1], n, sum); }
            }
        std::printf("sink check %s\n", ok ? "OK" : "FAIL");
        return ok ? 0 : 1;
    }
    double err2 = 0, ref2 = 0, max_rel = 0, cross = 0;
    const int per = gemv ? (q4 ? 32 : 16) * nb : nd;
    std::vector<double> ref(std::max(per, 96));
    for (int c = 0; c < C; c++)
        for (int t = 0; t < T; t++) {
            const uint8_t* w = in.data() + c * ch_bytes + ((size_t)t * task_units + x_units) * UNIT;
            const float* xr = xf.data() + ((size_t)c * T + t) * std::max(nc * 256, n);
            const float* y = out.data() + ((size_t)c * T + t) * y_units * Y_UNIT;
            for (int g = 0; g < (gemv ? G : 1); g++) {
                if (gemv) ref_group(ref.data(), w + (size_t)g * nc * nb * UNIT, nc, nb, q4, xr);
                else
                    for (int r = 0; r < nd; r++) {
                        const uint16_t* row = (const uint16_t*)(w + (size_t)r * UNIT);
                        double s = 0;
                        for (int i = 0; i < n; i++) s += (double)bf2f(row[i]) * xr[i];
                        ref[r] = s;
                    }
                double scale = 0;
                for (int i = 0; i < per; i++) scale = std::max(scale, std::fabs(ref[i]));
                for (int i = 0; i < per; i++) {
                    const double yv = gemv ? y[g * Y_UNIT + i] : y[(i / Y_UNIT) * Y_UNIT + i % Y_UNIT];
                    const double e = yv - ref[i];
                    err2 += e * e; ref2 += ref[i] * ref[i]; cross += e * ref[i];
                    max_rel = std::max(max_rel, std::fabs(e) / scale);
                    if (c == 0 && t == 0 && g == 0 && i < 4) std::printf("y[%d] npu %.6f ref %.6f\n", i, yv, ref[i]);
                }
            }
        }
    const double rel = std::sqrt(err2 / ref2);
    // bf16 rounding of the Q4_K group partials gives ~1e-3; Q8 (two limbs) and OP_DOT (fp32) far less
    const double tol = q4 ? 3e-3 : 1e-4;
    std::printf("%s rel rms err %.3e (scale bias %+.2e), max err / max |y| %.3e: %s\n", mode.c_str(), rel, cross / ref2, max_rel,
                rel < tol ? "PASSED" : "FAILED");
    return rel < tol ? 0 : 1;
}

// The MoE of a decode layer in one run: router (OP_DOT, 16 bf16 rows on each of the 16 channels, x as bf16 hi + lo),
// top-k (core (0, 4) + hub: softmax top 8), and the 8 chosen experts (column e = slot e, its two cores = the two
// halves; gate_up, SiLU-GLU and down on the cores), the experts' weights reached by the hub at absolute device
// addresses. run.exe moe [iters]: synthetic weights, checks logits, ids, weights and every expert half against an
// fp64 reference.
static constexpr int OP_EXPERT = 3, OP_DOT = 4, OP_TOPK = 5;
static constexpr int NE = 256, D = 2048, FF = 512;
static constexpr size_t GU_HALF = (size_t)8 * 8 * 2 * UNIT, DN_HALF = (size_t)16 * 2 * 2 * UNIT;   // bytes per expert half

// One expert (fp64 from bf16 x): gate / up rows from its two gate_up halves ([g 8][cb 8][gate, up]), h = silu(gate) up
// rounded to bf16 as the cores do, then the down rows ([g 16][cb 2][2 blocks]): z[D]
static void ref_expert(double* z, const uint8_t* gu, const uint8_t* dn, const float* x) {
    std::vector<double> gr(64);
    std::vector<float> h(FF);
    for (int half = 0; half < 2; half++)
        for (int g = 0; g < 8; g++) {
            ref_group(gr.data(), gu + half * GU_HALF + (size_t)g * 16 * UNIT, 8, 2, true, x);
            for (int i = 0; i < 32; i++) {
                const float gv = (float)gr[i], uv = (float)gr[32 + i];
                h[256 * half + 32 * g + i] = bf2f(f2bf(gv * uv / (1.0f + std::exp(-gv))));
            }
        }
    for (int half = 0; half < 2; half++)
        for (int g = 0; g < 16; g++) ref_group(z + 1024 * half + 64 * g, dn + half * DN_HALF + (size_t)g * 4 * UNIT, 2, 2, true, h.data());
}

static int moe_test(int iters) {
    xrt::device dev(0);
    npu_xclbin_manager* mgr;
    npu_app app = open_app(dev, mgr);
    // io: headers (router 2 units: x hi + lo; top-k 1; experts 1), then y areas (router: 2 units, as the top-k reads them)
    const size_t R_HDR = 0, T_HDR = 2 * UNIT, E_HDR = 3 * UNIT, RY = 4 * UNIT, TY = 6 * UNIT, EY = TY + Y_UNIT * 4;
    const size_t IO = EY + (size_t)16 * 16 * Y_UNIT * 4;
    buffer<uint8_t> io = app.create_bo_buffer<uint8_t>(IO);
    buffer<uint8_t> rw = app.create_bo_buffer<uint8_t>((size_t)16 * 16 * UNIT);
    buffer<uint8_t> gu = app.create_bo_buffer<uint8_t>((size_t)NE * 2 * GU_HALF);
    buffer<uint8_t> dn = app.create_bo_buffer<uint8_t>((size_t)NE * 2 * DN_HALF);
    const auto t0 = std::chrono::steady_clock::now();
    fill_q4k(gu.data(), (size_t)NE * 2 * GU_HALF / UNIT);
    fill_q4k(dn.data(), (size_t)NE * 2 * DN_HALF / UNIT);
    gu.sync_to_device();
    dn.sync_to_device();
    std::printf("weights %.1f s\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());

    // x (fp32; the experts take bf16 x = x hi), router W bf16 (as the model's)
    std::vector<float> x(D), xh(D), W((size_t)NE * D);
    std::vector<uint16_t> xhi(D), xlo(D);
    for (int i = 0; i < D; i++) {
        x[i] = (float)nrand();
        xhi[i] = f2bf(x[i]);
        xlo[i] = f2bf(x[i] - bf2f(xhi[i]));
        xh[i] = bf2f(xhi[i]);
    }
    const float wscale = getenv("MOE_WSCALE") ? (float)atof(getenv("MOE_WSCALE")) : 0.02f;
    for (auto& v : W) v = bf2f(f2bf((float)(wscale * nrand())));
    // router weights: channel c = experts 16 c .. 16 c + 15, one bf16 row per unit
    memset(rw.data(), 0, rw.size());
    for (int e = 0; e < NE; e++)
        for (int k = 0; k < D; k++) ((uint16_t*)(rw.data() + (size_t)e * UNIT))[k] = f2bf(W[(size_t)e * D + k]);
    rw.sync_to_device();
    memset(io.data(), 0, IO);
    int* rh = (int*)(io.data() + R_HDR);
    rh[0] = OP_DOT; rh[1] = 16; rh[2] = D; rh[3] = 1;
    memcpy(io.data() + R_HDR + X_OFF, xhi.data(), 2 * D);
    memcpy(io.data() + R_HDR + X_OFF + 2 * D, xlo.data(), 2 * D);
    ((int*)(io.data() + T_HDR))[0] = OP_TOPK;
    ((int*)(io.data() + T_HDR))[1] = 16;
    ((int*)(io.data() + E_HDR))[0] = OP_EXPERT;
    memcpy(io.data() + E_HDR + X_OFF, xhi.data(), 2 * D);

    const uint64_t gu_a = gu.bo().address() + 0x80000000ull, dn_a = dn.bo().address() + 0x80000000ull;
    npu_sequence* seq = app.seq();
    seq->clear_cmds();
    auto chn = [](int r) { return r ? it_channel_1 : it_channel_0; };
    // the BDs the hub points at the experts: linear, not started
    for (int col = 0; col < 8; col++)
        for (int b = 12; b < 16; b++)
            seq->npu_dma_memcpy_nd(1, 0, MM2S, IT[col], npu_bd_id(b), chn(b & 1), {0, 0, 0, 0}, {1, 1, 1, (uint32_t)UNIT}, {0, 0, 0, 1}, -1, 0, false, normal_cache, 15, false);
    seq->npu_maskwrite(HUB, 0x32038, 1, 1);
    seq->rtp_write(HUB, HUB_ARGS + 4 * 4, 0);
    seq->rtp_write(HUB, HUB_ARGS + 4 * 11, (uint32_t)gu_a);
    seq->rtp_write(HUB, HUB_ARGS + 4 * 12, (uint32_t)(gu_a >> 32));
    seq->rtp_write(HUB, HUB_ARGS + 4 * 13, (uint32_t)dn_a);
    seq->rtp_write(HUB, HUB_ARGS + 4 * 14, (uint32_t)(dn_a >> 32));
    seq->rtp_write(HUB, HUB_ARGS + 4 * 15, 1);
    // MOE_ROUTER_ONLY=1 (timing): the router step alone, the hub not started
    const bool ronly = getenv("MOE_ROUTER_ONLY") && atoi(getenv("MOE_ROUTER_ONLY"));
    if (!ronly) seq->rtp_write(HUB, HUB_START_LOCK, 1);
    // router
    for (int c = 0; c < 16; c++) {
        const int col = c % 8, r = c / 8;
        seq->npu_dma_memcpy_nd(4, 0, S2MM, IT[col], npu_bd_id(8 + r), chn(r), {0, 0, 0, (uint32_t)((RY + c * Y_UNIT * 4) / 4)}, {1, 1, 1, (uint32_t)Y_UNIT}, {0, 0, 0, 1});
        seq->npu_dma_memcpy_nd(1, 0, MM2S, IT[col], npu_bd_id(2 * r), chn(r), {0, 0, 0, (uint32_t)R_HDR}, {1, 1, 1, (uint32_t)(2 * UNIT)}, {0, 0, 0, 1});
        seq->npu_dma_memcpy_nd(1, 1, MM2S, IT[col], npu_bd_id(2 * r + 1), chn(r), {0, 0, 0, (uint32_t)(c * 16 * UNIT)}, {1, 1, 1, (uint32_t)(16 * UNIT)}, {0, 0, 0, 1});
    }
    for (int c = 0; c < 16; c++) seq->npu_dma_wait(IT[c % 8], S2MM, chn(c / 8));
    // top-k on core (0, 4), then the expert headers; the hub pushes the weights
    if (!ronly) {
        seq->npu_dma_memcpy_nd(4, 0, S2MM, IT[0], npu_bd_id(10), it_channel_1, {0, 0, 0, (uint32_t)(TY / 4)}, {1, 1, 1, (uint32_t)Y_UNIT}, {0, 0, 0, 1});
        seq->npu_dma_memcpy_nd(1, 0, MM2S, IT[0], npu_bd_id(6), it_channel_1, {0, 0, 0, (uint32_t)T_HDR}, {1, 1, 1, (uint32_t)UNIT}, {0, 0, 0, 1});
        seq->npu_dma_memcpy_nd(1, 0, MM2S, IT[0], npu_bd_id(7), it_channel_1, {0, 0, 0, (uint32_t)RY}, {1, 1, 1, (uint32_t)(2 * UNIT)}, {0, 0, 0, 1});
        for (int c = 0; c < 16; c++) {
            const int col = c % 8, r = c / 8;
            seq->npu_dma_memcpy_nd(4, 0, S2MM, IT[col], npu_bd_id(8 + r), chn(r), {0, 0, 0, (uint32_t)((EY + (size_t)c * 16 * Y_UNIT * 4) / 4)}, {1, 1, 1, (uint32_t)(16 * Y_UNIT)}, {0, 0, 0, 1});
            seq->npu_dma_memcpy_nd(1, 0, MM2S, IT[col], npu_bd_id(4 + r), chn(r), {0, 0, 0, (uint32_t)E_HDR}, {1, 1, 1, (uint32_t)UNIT}, {0, 0, 0, 1});
        }
        seq->npu_dma_wait(IT[0], S2MM, it_channel_1);
        for (int c = 0; c < 16; c++) seq->npu_dma_wait(IT[c % 8], S2MM, chn(c / 8));
    }
    seq->cmds2seq();

    // reference routing: fp64 logits of fp32 x, softmax over the top 8
    std::vector<double> logit(NE);
    for (int e = 0; e < NE; e++) {
        double s = 0;
        for (int i = 0; i < D; i++) s += (double)W[(size_t)e * D + i] * x[i];
        logit[e] = s;
    }
    std::vector<int> idx(NE);
    for (int e = 0; e < NE; e++) idx[e] = e;
    std::partial_sort(idx.begin(), idx.begin() + 8, idx.end(), [&](int a, int b) { return logit[a] > logit[b]; });
    std::vector<int> ref_id(idx.begin(), idx.begin() + 8);
    std::vector<double> ref_w(8);
    double sum = 0;
    for (int k = 0; k < 8; k++) sum += ref_w[k] = std::exp(logit[idx[k]] - logit[idx[0]]);
    for (int k = 0; k < 8; k++) ref_w[k] /= sum;

    double us = 0;
    for (int it = 0; it <= iters; it++) {
        for (size_t i = RY; i < IO; i += 4) *(float*)(io.data() + i) = -1.0f;
        io.sync_to_device();
        const auto t1 = std::chrono::steady_clock::now();
        xrt::run run = app.create_run(io, rw);
        run.start();
        const ert_cmd_state st = wait_run(run, 5000);
        if (it > 0) us += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t1).count();
        io.sync_from_device();
        if (st != ERT_CMD_STATE_COMPLETED) {
            std::printf("run state %d\nlogit err per channel:", (int)st);
            for (int c = 0; c < 16; c++) {
                double m = 0;
                for (int i = 0; i < 16; i++) m = std::max(m, std::fabs(*(float*)(io.data() + RY + (c * Y_UNIT + i) * 4) - logit[16 * c + i]));
                std::printf(" %.1e", m);
            }
            std::printf("\ntopk unit:");
            for (int k = 0; k < 16; k++) std::printf(" %08x", ((uint32_t*)(io.data() + TY))[k]);
            std::printf("\nref ids:");
            for (int k = 0; k < 8; k++) std::printf(" %d", ref_id[k]);
            std::printf("\nexpert y units written per channel:");
            for (int c = 0; c < 16; c++) {
                int n = 0;
                for (int u = 0; u < 16; u++) n += *(float*)(io.data() + EY + ((size_t)c * 16 + u) * Y_UNIT * 4) != -1.0f;
                std::printf(" %d", n);
            }
            std::printf("\n");
            return 2;
        }
    }
    if (ronly) { std::printf("router only: %.1f us per run (%d iters)\n", us / std::max(iters, 1), iters); return 0; }
    double lerr = 0, lref = 0;
    for (int e = 0; e < NE; e++) {
        lerr = std::max(lerr, std::fabs(*(float*)(io.data() + RY + ((e / 16) * Y_UNIT + e % 16) * 4) - logit[e]));
        lref = std::max(lref, std::fabs(logit[e]));
    }
    const int32_t* tid = (const int32_t*)(io.data() + TY);
    const float* tw = (const float*)(io.data() + TY) + 8;
    bool ids_ok = true;
    std::printf("logits max abs err %.3e (max |logit| %.3f)\nids  npu:", lerr, lref);
    for (int k = 0; k < 8; k++) { std::printf(" %d", tid[k]); ids_ok &= tid[k] == ref_id[k]; }
    std::printf("\n     ref:");
    for (int k = 0; k < 8; k++) std::printf(" %d", ref_id[k]);
    double werr = 0;
    for (int k = 0; k < 8; k++) werr = std::max(werr, std::fabs(tw[k] - ref_w[k]));
    std::printf("\nweights max abs err %.3e (w0 npu %.6f ref %.6f)\n", werr, tw[0], ref_w[0]);
    // experts, from the NPU's ids
    double err2 = 0, ref2 = 0, out_err2 = 0, out_ref2 = 0;
    std::vector<double> out(D, 0.0), out_ref(D, 0.0), z(D);
    for (int e = 0; e < 8; e++) {
        const int id = tid[e];
        if (id < 0 || id >= NE) { std::printf("bad id %d\n", id); return 1; }
        ref_expert(z.data(), gu.data() + (size_t)id * 2 * GU_HALF, dn.data() + (size_t)id * 2 * DN_HALF, xh.data());
        for (int r = 0; r < 2; r++) {
            const float* y = (const float*)(io.data() + EY) + (size_t)(e + 8 * r) * 16 * Y_UNIT;
            for (int g = 0; g < 16; g++)
                for (int i = 0; i < 64; i++) {
                    const int row = 1024 * r + 64 * g + i;
                    const double d = y[g * Y_UNIT + i] - z[row];
                    err2 += d * d; ref2 += z[row] * z[row];
                    out[row] += tw[e] * y[g * Y_UNIT + i];
                    out_ref[row] += ref_w[e] * z[row];
                }
            if (e == 0) std::printf("slot 0 half %d: y[0..1] npu %.5f %.5f ref %.5f %.5f\n", r, y[0], y[1], z[1024 * r], z[1024 * r + 1]);
        }
    }
    for (int i = 0; i < D; i++) { const double d = out[i] - out_ref[i]; out_err2 += d * d; out_ref2 += out_ref[i] * out_ref[i]; }
    const double rel = std::sqrt(err2 / ref2), orel = std::sqrt(out_err2 / out_ref2);
    const bool ok = ids_ok && werr < 1e-4 && rel < 1e-2;
    std::printf("experts rel rms err %.3e, moe out rel rms err %.3e; %.1f us per run (%d iters): %s\n", rel, orel, us / std::max(iters, 1), iters,
                ok ? "PASSED" : "FAILED");
    return ok ? 0 : 1;
}

// A resident run polled by the host (hub cmd_poll): the hub re-reads a command word in DDR through core (0, 4) and
// echoes it to DDR; the host writes K new words gap_us apart and times each until its echo, then writes the end word.
//   run.exe cmd [K] [gap_us] [max_polls]   CLF=1: clflush instead of BO syncs
static int cmd_probe(int K, int gap_us, int R) {
    constexpr uint32_t END = 0xFFFFFFFFu;
    const bool clf = getenv("CLF") && atoi(getenv("CLF"));
    xrt::device dev(0);
    npu_xclbin_manager* mgr;
    npu_app app = open_app(dev, mgr);
    buffer<uint8_t> in = app.create_bo_buffer<uint8_t>(4 * UNIT);
    buffer<float> out = app.create_bo_buffer<float>(2 * Y_UNIT);
    memset(in.data(), 0, 4 * UNIT);
    int* h = (int*)in.data();
    h[0] = 5; h[1] = 1;                  // OP_TOPK over 1 channel's 16 words: the command word is unit 1's first
    h = (int*)(in.data() + 3 * UNIT);
    h[0] = 1; h[1] = 0;                  // the end: OP_SINK of 0 units to core (0, 3)
    volatile uint32_t* cmd = (volatile uint32_t*)(in.data() + UNIT);
    volatile uint32_t* echo = (volatile uint32_t*)out.data();
    in.sync_to_device();
    for (int i = 0; i < 2 * Y_UNIT; i++) out.data()[i] = 0;
    out.sync_to_device();

    npu_sequence* seq = app.seq();
    seq->clear_cmds();
    // written, not started: the hub pushes them (poll: 3 units to channel 8, echo: its y; end: 1 unit to channel 0)
    seq->npu_dma_memcpy_nd(1, 0, MM2S, IT0, npu_bd_id(5), it_channel_1, {0, 0, 0, 0}, {1, 1, 1, (uint32_t)(3 * UNIT)}, {0, 0, 0, 1}, -1, 0, false, normal_cache, 15, false);
    seq->npu_dma_memcpy_nd(4, 1, S2MM, IT0, npu_bd_id(6), it_channel_1, {0, 0, 0, 0}, {1, 1, 1, (uint32_t)Y_UNIT}, {0, 0, 0, 1}, -1, 0, false, normal_cache, 15, false);
    seq->npu_dma_memcpy_nd(1, 0, MM2S, IT0, npu_bd_id(4), it_channel_0, {0, 0, 0, (uint32_t)(3 * UNIT)}, {1, 1, 1, (uint32_t)UNIT}, {0, 0, 0, 1}, -1, 0, false, normal_cache, 15, false);
    const bool tok = getenv("TOK") && atoi(getenv("TOK"));   // TOK=1: the hub queues the end's y with the token
    if (tok) seq->npu_dma_memcpy_nd(4, 1, S2MM, IT0, npu_bd_id(2), it_channel_0, {0, 0, 0, (uint32_t)Y_UNIT}, {1, 1, 1, (uint32_t)Y_UNIT}, {0, 0, 0, 1}, -1, 0, false, normal_cache, 15, false);
    else seq->npu_dma_memcpy_nd(4, 1, S2MM, IT0, npu_bd_id(2), it_channel_0, {0, 0, 0, (uint32_t)Y_UNIT}, {1, 1, 1, (uint32_t)Y_UNIT}, {0, 0, 0, 1});
    seq->npu_maskwrite(HUB, 0x32038, 1, 1);
    seq->rtp_write(HUB, HUB_ARGS + 16, 0u);
    seq->rtp_write(HUB, HUB_ARGS + 32, tok ? 1u : 0u);
    seq->rtp_write(HUB, HUB_ARGS + 24, (uint32_t)R);
    seq->rtp_write(HUB, HUB_ARGS + 28, getenv("XBD") ? (uint32_t)atoi(getenv("XBD")) : 0u);   // dummy BD writes per poll
    seq->rtp_write(HUB, HUB_ARGS + 60, 2u);
    seq->rtp_write(HUB, HUB_START_LOCK, 1);
    seq->npu_dma_wait(IT0, S2MM, it_channel_0);
    seq->cmds2seq();

    using clk = std::chrono::steady_clock;
    auto us_of = [](clk::duration d) { return std::chrono::duration<double, std::micro>(d).count(); };
    auto put = [&](uint32_t v) {
        *cmd = v;
        if (clf) { _mm_clflush((const void*)cmd); _mm_mfence(); }
        else in.bo().sync(XCL_BO_SYNC_BO_TO_DEVICE, 64, UNIT);
    };
    auto get = [&](int i) {
        if (clf) { _mm_clflush((const void*)echo); _mm_mfence(); }
        else out.bo().sync(XCL_BO_SYNC_BO_FROM_DEVICE, 64, 0);
        return echo[i];
    };
    xrt::run run = app.create_run(in, out);
    const auto ts = clk::now();
    run.start();
    // the first echo: the run is resident and polling
    uint32_t polls0 = 0;
    while (get(1) == 0 && us_of(clk::now() - ts) < 50000) {}
    std::printf("first poll after %.1f us\n", us_of(clk::now() - ts));
    std::vector<double> rt, sync_us;
    bool ok = true;
    const auto te = clk::now();
    for (int k = 1; k <= K && ok; k++) {
        std::this_thread::sleep_for(std::chrono::microseconds(gap_us));
        const auto t0 = clk::now();
        put((uint32_t)k);
        const auto t1 = clk::now();
        while (get(0) != (uint32_t)k)
            if (us_of(clk::now() - t0) > 50000) { std::printf("no echo of %d in 50 ms (echo %u, polls %u)\n", k, echo[0], echo[1]); ok = false; break; }
        rt.push_back(us_of(clk::now() - t0));
        sync_us.push_back(us_of(t1 - t0));
        if (k == 1) polls0 = echo[1];
    }
    const double span = us_of(clk::now() - te);
    const uint32_t polls1 = get(1);
    if (!getenv("NOEND")) put(END);   // NOEND=1: the hub's poll bound ends the run (a host that died)
    const ert_cmd_state st = wait_run(run, 5000);
    const double total = us_of(clk::now() - ts);
    if (st != ERT_CMD_STATE_COMPLETED) return 2;
    if (!rt.empty()) {
        auto pct = [](std::vector<double> v, double p) { std::sort(v.begin(), v.end()); return v[(size_t)(p * (v.size() - 1))]; };
        std::printf("cmd %s K=%zu gap %d us: round trip p10 %.1f p50 %.1f p90 %.1f max %.1f us (host write %.1f us); %.2f us per poll; run %.1f ms, last echo %u\n",
                    clf ? "clflush" : "sync", rt.size(), gap_us, pct(rt, 0.1), pct(rt, 0.5), pct(rt, 0.9), pct(rt, 1.0), pct(sync_us, 0.5),
                    span / std::max(1u, polls1 - polls0), total / 1e3, echo[0]);
    }
    return ok ? 0 : 1;
}

// Persistent decode (hub args[15] = 4) against the per-run sequences: one run executes phases the host writes as
// command blocks (kernel/hub.cc persist), each a list of BD entries the hub programs and pushes; the host sees a phase
// end by sentinels in its y. The BOs' device addresses come from capture runs (hub args[15] = 3), and the persist run
// binds none of the weight BOs. Checks a dense Q8 round, the router and the experts (routed by the hub) bit for bit
// against the regular runs, times both, then the run's three ends (K_END with the token, K_END_SINK, the watchdog).
//   run.exe persist [iters] [idle_polls]
namespace pst {
constexpr uint32_t E_S2MM = 1u << 4, E_TOKEN = 1u << 9, E_EXPERT = 1u << 10, E_ROUTE = 1u << 11, K_END = 1, K_END_SINK = 2;
constexpr int CMD_SEQ = 4, CMD_N = 5, CMD_KIND = 6, CMD_E = 8, CMD_SEQ_END = 1151, MAX_E = 160;
constexpr uint32_t SENT = 0xFFFFFFFFu;
// io: the command block, the sink header, a dense header, router / top-k / expert headers, then y
constexpr size_t CMD = 0, SINK_HDR = UNIT, D_HDR = 2 * UNIT, R_HDR = 3 * UNIT, T_HDR = 5 * UNIT, E_HDR = 6 * UNIT, RY = 7 * UNIT,
                 TY = 9 * UNIT, EY = TY + Y_UNIT * 4, YD = EY + (size_t)16 * 16 * Y_UNIT * 4, SINK_Y = YD + (size_t)16 * 8 * Y_UNIT * 4,
                 CAP_Y = SINK_Y + Y_UNIT * 4, IO = CAP_Y + Y_UNIT * 4;

struct entry { uint32_t ctl, words; uint64_t addr; };
struct phase { std::vector<entry> e; std::vector<size_t> sent; uint32_t kind = 0; };

static void flush(const void* p, size_t n) {
    for (size_t i = 0; i < n + 64; i += 64) _mm_clflush((const char*)p + i);
    _mm_mfence();
}
static uint32_t ctl(int col, int ch, uint32_t bd, uint32_t flags = 0) { return (uint32_t)col | (uint32_t)ch << 3 | bd << 5 | flags; }
}  // namespace pst

static int persist_test(int iters, int idle) {
    using namespace pst;
    using clk = std::chrono::steady_clock;
    auto us_of = [](clk::duration d) { return std::chrono::duration<double, std::micro>(d).count(); };
    auto chn = [](int r) { return r ? it_channel_1 : it_channel_0; };
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    // PST_STAGE: stop after 1 the capture, 2 the regular runs, 3 the first persist phase
    const int stage = getenv("PST_STAGE") ? atoi(getenv("PST_STAGE")) : 9;
    xrt::device dev(0);
    npu_xclbin_manager mgr(npu_device::device_npu2, &dev, false);
    npu_app_manager* am = mgr.register_xclbin("build/xclbins/decode.xclbin");
    npu_app a_dense = am->create_app(), a_moe = am->create_app(), a_cap = am->create_app(), a_pst = am->create_app();
    // a dense Q8 round: 16 channels of G groups (nb units over nc column blocks)
    constexpr int G = 2, nc = 8, nb = 4;
    const size_t w_ch = (size_t)G * nc * nb * UNIT;
    buffer<uint8_t> io = a_dense.create_bo_buffer<uint8_t>(IO);
    buffer<uint8_t> wd = a_dense.create_bo_buffer<uint8_t>(16 * w_ch);
    buffer<uint8_t> rw = a_dense.create_bo_buffer<uint8_t>((size_t)16 * 16 * UNIT);
    buffer<uint8_t> gu = a_dense.create_bo_buffer<uint8_t>((size_t)NE * 2 * GU_HALF);
    buffer<uint8_t> dn = a_dense.create_bo_buffer<uint8_t>((size_t)NE * 2 * DN_HALF);
    buffer<uint8_t> dummy = a_dense.create_bo_buffer<uint8_t>(4096);
    fill_q8(wd.data(), 16 * w_ch / UNIT);
    fill_q4k(gu.data(), (size_t)NE * 2 * GU_HALF / UNIT);
    fill_q4k(dn.data(), (size_t)NE * 2 * DN_HALF / UNIT);
    memset(rw.data(), 0, rw.size());
    for (int e = 0; e < NE; e++)
        for (int k = 0; k < D; k++) ((uint16_t*)(rw.data() + (size_t)e * UNIT))[k] = f2bf((float)(0.02 * nrand()));
    memset(io.data(), 0, IO);
    uint8_t* b = io.data();
    ((int*)(b + CMD))[0] = OP_TOPK;   // [1] 0: the poll
    ((int*)(b + SINK_HDR))[0] = 1;    // OP_SINK of 0 units
    {
        int* h = (int*)(b + D_HDR);
        h[0] = 8; h[1] = G; h[2] = nc; h[3] = nb;
        for (int i = 0; i < nc * 256; i++) ((uint16_t*)(b + D_HDR + X_OFF))[i] = f2bf((float)nrand());
        h = (int*)(b + R_HDR);
        h[0] = OP_DOT; h[1] = 16; h[2] = D; h[3] = 1;
        for (int i = 0; i < D; i++) {
            const float v = (float)nrand();
            const uint16_t hi = f2bf(v), lo = f2bf(v - bf2f(hi));
            ((uint16_t*)(b + R_HDR + X_OFF))[i] = hi;
            ((uint16_t*)(b + R_HDR + X_OFF + 2 * D))[i] = lo;
            ((uint16_t*)(b + E_HDR + X_OFF))[i] = hi;
        }
        ((int*)(b + T_HDR))[0] = OP_TOPK; ((int*)(b + T_HDR))[1] = 16;
        ((int*)(b + E_HDR))[0] = OP_EXPERT;
    }
    for (auto* p : {&io, &wd, &rw, &gu, &dn}) p->sync_to_device();

    // regular runs: the dense round (io, wd); router + top-k + experts (io, rw, gu, dn) as the engine's moe_app
    {
        npu_sequence* seq = a_dense.seq();
        seq->clear_cmds();
        for (int c = 0; c < 16; c++) {
            const int col = c % 8, r = c / 8;
            seq->npu_dma_memcpy_nd(4, 0, S2MM, IT[col], npu_bd_id(8 + r), chn(r), {0, 0, 0, (uint32_t)((YD + c * G * Y_UNIT * 4) / 4)}, {1, 1, 1, (uint32_t)(G * Y_UNIT)}, {0, 0, 0, 1});
            seq->npu_dma_memcpy_nd(1, 0, MM2S, IT[col], npu_bd_id(2 * r), chn(r), {0, 0, 0, (uint32_t)D_HDR}, {1, 1, 1, (uint32_t)UNIT}, {0, 0, 0, 1});
            seq->npu_dma_memcpy_nd(1, 1, MM2S, IT[col], npu_bd_id(2 * r + 1), chn(r), {0, 0, 0, (uint32_t)(c * w_ch)}, {1, 1, 1, (uint32_t)w_ch}, {0, 0, 0, 1});
        }
        for (int c = 0; c < 16; c++) seq->npu_dma_wait(IT[c % 8], S2MM, chn(c / 8));
        seq->cmds2seq();
    }
    {
        npu_sequence* seq = a_moe.seq();
        seq->clear_cmds();
        for (int col = 0; col < 8; col++)
            for (int bd = 12; bd < 16; bd++)
                seq->npu_dma_memcpy_nd(1, col == 0 && bd == 12 ? 2 : col == 0 && bd == 14 ? 3 : 0, MM2S, IT[col], npu_bd_id(bd), chn(bd & 1), {0, 0, 0, 0}, {1, 1, 1, (uint32_t)UNIT}, {0, 0, 0, 1}, -1, 0, false, normal_cache, 15, false);
        seq->npu_maskwrite(HUB, 0x32038, 1, 1);
        seq->rtp_write(HUB, HUB_ARGS + 4 * 4, 0);
        seq->rtp_write(HUB, HUB_ARGS + 4 * 15, 1);
        seq->rtp_write(HUB, HUB_START_LOCK, 1);
        for (int c = 0; c < 16; c++) {
            const int col = c % 8, r = c / 8;
            seq->npu_dma_memcpy_nd(4, 0, S2MM, IT[col], npu_bd_id(8 + r), chn(r), {0, 0, 0, (uint32_t)((RY + c * Y_UNIT * 4) / 4)}, {1, 1, 1, (uint32_t)Y_UNIT}, {0, 0, 0, 1});
            seq->npu_dma_memcpy_nd(1, 0, MM2S, IT[col], npu_bd_id(2 * r), chn(r), {0, 0, 0, (uint32_t)R_HDR}, {1, 1, 1, (uint32_t)(2 * UNIT)}, {0, 0, 0, 1});
            seq->npu_dma_memcpy_nd(1, 1, MM2S, IT[col], npu_bd_id(2 * r + 1), chn(r), {0, 0, 0, (uint32_t)(c * 16 * UNIT)}, {1, 1, 1, (uint32_t)(16 * UNIT)}, {0, 0, 0, 1});
        }
        for (int c = 0; c < 16; c++) seq->npu_dma_wait(IT[c % 8], S2MM, chn(c / 8));
        seq->npu_dma_memcpy_nd(4, 0, S2MM, IT[0], npu_bd_id(10), it_channel_1, {0, 0, 0, (uint32_t)(TY / 4)}, {1, 1, 1, (uint32_t)Y_UNIT}, {0, 0, 0, 1});
        seq->npu_dma_memcpy_nd(1, 0, MM2S, IT[0], npu_bd_id(6), it_channel_1, {0, 0, 0, (uint32_t)T_HDR}, {1, 1, 1, (uint32_t)UNIT}, {0, 0, 0, 1});
        seq->npu_dma_memcpy_nd(1, 0, MM2S, IT[0], npu_bd_id(7), it_channel_1, {0, 0, 0, (uint32_t)RY}, {1, 1, 1, (uint32_t)(2 * UNIT)}, {0, 0, 0, 1});
        for (int c = 0; c < 16; c++) {
            const int col = c % 8, r = c / 8;
            seq->npu_dma_memcpy_nd(4, 0, S2MM, IT[col], npu_bd_id(8 + r), chn(r), {0, 0, 0, (uint32_t)((EY + (size_t)c * 16 * Y_UNIT * 4) / 4)}, {1, 1, 1, (uint32_t)(16 * Y_UNIT)}, {0, 0, 0, 1});
            seq->npu_dma_memcpy_nd(1, 0, MM2S, IT[col], npu_bd_id(4 + r), chn(r), {0, 0, 0, (uint32_t)E_HDR}, {1, 1, 1, (uint32_t)UNIT}, {0, 0, 0, 1});
        }
        seq->npu_dma_wait(IT[0], S2MM, it_channel_1);
        for (int c = 0; c < 16; c++) seq->npu_dma_wait(IT[c % 8], S2MM, chn(c / 8));
        seq->cmds2seq();
    }
    // capture: shim 0 BDs 12-15 on run arguments 0-3; the top-k's y unit carries their address words to CAP_Y
    {
        npu_sequence* seq = a_cap.seq();
        seq->clear_cmds();
        for (int k = 0; k < 4; k++)
            seq->npu_dma_memcpy_nd(1, k, MM2S, IT0, npu_bd_id(12 + k), chn(k & 1), {0, 0, 0, 0}, {1, 1, 1, (uint32_t)UNIT}, {0, 0, 0, 1}, -1, 0, false, normal_cache, 15, false);
        seq->npu_maskwrite(HUB, 0x32038, 1, 1);
        seq->rtp_write(HUB, HUB_ARGS + 4 * 4, 0);
        seq->rtp_write(HUB, HUB_ARGS + 4 * 15, 3);
        seq->rtp_write(HUB, HUB_START_LOCK, 1);
        seq->npu_dma_memcpy_nd(4, 0, S2MM, IT0, npu_bd_id(11), it_channel_1, {0, 0, 0, (uint32_t)(CAP_Y / 4)}, {1, 1, 1, (uint32_t)Y_UNIT}, {0, 0, 0, 1});
        seq->npu_dma_memcpy_nd(1, 0, MM2S, IT0, npu_bd_id(2), it_channel_1, {0, 0, 0, (uint32_t)T_HDR}, {1, 1, 1, (uint32_t)UNIT}, {0, 0, 0, 1});
        seq->npu_dma_memcpy_nd(1, 0, MM2S, IT0, npu_bd_id(3), it_channel_1, {0, 0, 0, (uint32_t)RY}, {1, 1, 1, (uint32_t)(2 * UNIT)}, {0, 0, 0, 1});
        seq->npu_dma_wait(IT0, S2MM, it_channel_1);
        seq->cmds2seq();
    }
    // persist: placeholders for every BD the hub programs, the poll / sink / end BDs of column 0; waits for the token
    {
        npu_sequence* seq = a_pst.seq();
        seq->clear_cmds();
        for (int col = 0; col < 8; col++) {
            for (int bd : {0, 1, 2, 3, 4, 5, 12, 13, 14, 15})
                seq->npu_dma_memcpy_nd(1, 0, MM2S, IT[col], npu_bd_id(bd), chn(bd < 4 ? bd >= 2 : bd & 1), {0, 0, 0, 0}, {1, 1, 1, (uint32_t)UNIT}, {0, 0, 0, 1}, -1, 0, false, normal_cache, 15, false);
            for (int r = 0; r < 2; r++)
                seq->npu_dma_memcpy_nd(4, 0, S2MM, IT[col], npu_bd_id(8 + r), chn(r), {0, 0, 0, 0}, {1, 1, 1, (uint32_t)Y_UNIT}, {0, 0, 0, 1}, -1, 0, false, normal_cache, 15, false);
        }
        seq->npu_dma_memcpy_nd(1, 0, MM2S, IT0, npu_bd_id(6), it_channel_1, {0, 0, 0, (uint32_t)CMD}, {1, 1, 1, (uint32_t)UNIT}, {0, 0, 0, 1}, -1, 0, false, normal_cache, 15, false);
        seq->npu_dma_memcpy_nd(1, 0, MM2S, IT0, npu_bd_id(7), it_channel_0, {0, 0, 0, (uint32_t)SINK_HDR}, {1, 1, 1, (uint32_t)UNIT}, {0, 0, 0, 1}, -1, 0, false, normal_cache, 15, false);
        seq->npu_dma_memcpy_nd(4, 0, S2MM, IT0, npu_bd_id(10), it_channel_0, {0, 0, 0, (uint32_t)(SINK_Y / 4)}, {1, 1, 1, (uint32_t)Y_UNIT}, {0, 0, 0, 1}, -1, 0, false, normal_cache, 15, false);
        seq->npu_dma_memcpy_nd(4, 0, S2MM, IT0, npu_bd_id(11), it_channel_1, {0, 0, 0, 0}, {1, 1, 1, (uint32_t)Y_UNIT}, {0, 0, 0, 1}, -1, 0, false, normal_cache, 15, false);
        seq->npu_maskwrite(HUB, 0x32038, 1, 1);
        seq->rtp_write(HUB, HUB_ARGS + 4 * 4, 0);
        seq->rtp_write(HUB, HUB_ARGS + 4 * 6, (uint32_t)idle);
        seq->rtp_write(HUB, HUB_ARGS + 4 * 15, 4);
        seq->rtp_write(HUB, HUB_START_LOCK, 1);
        seq->npu_dma_wait(IT0, S2MM, it_channel_0);
        seq->cmds2seq();
    }

    // 1. addresses
    auto capture = [&](buffer<uint8_t>& x, buffer<uint8_t>& y, buffer<uint8_t>& z, uint64_t* a) {
        xrt::run run = a_cap.create_run(io, x, y, z);
        run.start();
        if (wait_run(run, 5000) != ERT_CMD_STATE_COMPLETED) return false;
        io.bo().sync(XCL_BO_SYNC_BO_FROM_DEVICE, Y_UNIT * 4, CAP_Y);
        const uint32_t* w = (const uint32_t*)(b + CAP_Y);
        for (int k = 0; k < 4; k++) a[k] = (uint64_t)w[2 * k + 1] << 32 | w[2 * k];
        return true;
    };
    uint64_t A[4], B[4];
    if (!capture(wd, gu, dn, A) || !capture(rw, rw, rw, B)) return 2;
    const uint64_t a_io = A[0], a_wd = A[1], a_gu = A[2], a_dn = A[3], a_rw = B[1];
    std::printf("captured (word 2 as is): io %llx wd %llx gu %llx dn %llx rw %llx\n", (unsigned long long)a_io, (unsigned long long)a_wd,
                (unsigned long long)a_gu, (unsigned long long)a_dn, (unsigned long long)a_rw);
    std::printf("bo().address():          io %llx wd %llx gu %llx dn %llx rw %llx\n", (unsigned long long)io.bo().address(),
                (unsigned long long)wd.bo().address(), (unsigned long long)gu.bo().address(), (unsigned long long)dn.bo().address(),
                (unsigned long long)rw.bo().address());
    if (B[0] != a_io) { std::printf("io address differs between captures\n"); return 1; }
    if (stage == 1) return 0;

    // 2. the reference: regular runs
    auto clear_y = [&]() {
        for (size_t i = RY; i < CAP_Y; i += 4) *(uint32_t*)(b + i) = 0x7FC00000u;
        io.bo().sync(XCL_BO_SYNC_BO_TO_DEVICE, CAP_Y - RY, RY);
    };
    clear_y();
    a_dense(io, wd);
    {
        xrt::run run = a_moe.create_run(io, rw, gu, dn);
        run.start();
        if (wait_run(run, 5000) != ERT_CMD_STATE_COMPLETED) return 2;
    }
    io.sync_from_device();
    std::vector<uint8_t> ref(b, b + IO);
    std::printf("regular runs done: top-k ids %d %d %d .. \n", ((int*)(b + TY))[0], ((int*)(b + TY))[1], ((int*)(b + TY))[2]);
    if (stage == 2) return 0;
    // the compared words: dense nb 16 of each y unit; router 16 per channel; top-k 16; experts 64 per y unit
    auto compare = [&](const char* what, bool moe = true) {
        int bad = 0;
        auto cmp = [&](size_t off, int n, const char* part) {
            if (memcmp(b + off, ref.data() + off, 4 * n)) {
                if (bad++ < 4) std::printf("  %s: %s differs at +%zu (%08x vs %08x)\n", what, part, off, *(uint32_t*)(b + off), *(uint32_t*)(ref.data() + off));
            }
        };
        for (int u = 0; u < 16 * G; u++) cmp(YD + u * Y_UNIT * 4, 16 * nb, "dense");
        if (!moe) return bad;
        for (int c = 0; c < 16; c++) cmp(RY + c * Y_UNIT * 4, 16, "router");
        cmp(TY, 16, "top-k");
        for (int u = 0; u < 16 * 16; u++) cmp(EY + u * Y_UNIT * 4, 64, "experts");
        return bad;
    };

    // 3. the phases
    auto at = [](uint64_t base, uint64_t off) { return base + off; };
    phase dense, router, experts;
    for (int c = 0; c < 16; c++) {
        const int col = c % 8, r = c / 8;
        dense.e.push_back({ctl(col, r, 8 + r, E_S2MM), (uint32_t)(G * Y_UNIT), at(a_io, YD + c * G * Y_UNIT * 4)});
        dense.e.push_back({ctl(col, r, 2 * r), UNIT / 4, at(a_io, D_HDR)});
        dense.e.push_back({ctl(col, r, 2 * r + 1), (uint32_t)(w_ch / 4), at(a_wd, c * w_ch)});
        dense.sent.push_back(YD + ((size_t)c * G + G - 1) * Y_UNIT * 4 + 95 * 4);
        router.e.push_back({ctl(col, r, 8 + r, E_S2MM), Y_UNIT, at(a_io, RY + c * Y_UNIT * 4)});
        router.e.push_back({ctl(col, r, 2 * r), 2 * UNIT / 4, at(a_io, R_HDR)});
        router.e.push_back({ctl(col, r, 2 * r + 1), 16 * UNIT / 4, at(a_rw, (size_t)c * 16 * UNIT)});
        router.sent.push_back(RY + c * Y_UNIT * 4 + 95 * 4);
    }
    experts.e.push_back({ctl(0, 1, 11, E_S2MM), Y_UNIT, at(a_io, TY)});
    experts.e.push_back({ctl(0, 1, 2), UNIT / 4, at(a_io, T_HDR)});
    experts.e.push_back({ctl(0, 1, 3), 2 * UNIT / 4, at(a_io, RY)});
    experts.sent.push_back(TY + 95 * 4);
    for (int c = 0; c < 16; c++) {
        const int col = c % 8, r = c / 8;
        experts.e.push_back({ctl(col, r, 8 + r, E_S2MM), 16 * Y_UNIT, at(a_io, EY + (size_t)c * 16 * Y_UNIT * 4)});
        experts.e.push_back({ctl(col, r, 4 + r), UNIT / 4, at(a_io, E_HDR)});
        experts.sent.push_back(EY + ((size_t)c * 16 + 15) * Y_UNIT * 4 + 95 * 4);
    }
    experts.e.push_back({E_ROUTE, 0, 0});
    for (int c = 0; c < 16; c++) {
        const int col = c % 8, r = c / 8;
        experts.e.push_back({ctl(col, r, 12 + r, E_EXPERT), (uint32_t)(GU_HALF / 4), at(a_gu, r * GU_HALF)});
        experts.e.push_back({ctl(col, r, 14 + r, E_EXPERT), (uint32_t)(DN_HALF / 4), at(a_dn, r * DN_HALF)});
    }

    uint32_t seq_no = 0;
    volatile uint32_t* cw = (volatile uint32_t*)(b + CMD);
    auto issue = [&](const phase& p) {
        for (size_t s : p.sent) { *(volatile uint32_t*)(b + s) = SENT; _mm_clflush(b + s); }
        uint32_t* e = (uint32_t*)(b + CMD) + CMD_E;
        for (size_t i = 0; i < p.e.size(); i++) {
            const uint64_t a = p.e[i].addr;
            // word 2 of the BD: the captured high bits above the address's 16
            const uint32_t hi = ((uint32_t)(a_io >> 32) & 0xFFFF0000u) | ((uint32_t)(a >> 32) & 0xFFFFu);
            e[4 * i] = p.e[i].ctl; e[4 * i + 1] = p.e[i].words; e[4 * i + 2] = (uint32_t)a; e[4 * i + 3] = hi;
        }
        cw[CMD_N] = (uint32_t)p.e.size();
        cw[CMD_KIND] = p.kind;
        flush(b + CMD, 4 * (CMD_E + 4 * p.e.size()));
        ++seq_no;
        cw[CMD_SEQ] = seq_no;
        cw[CMD_SEQ_END] = seq_no;
        _mm_clflush(b + CMD + 4 * CMD_SEQ);
        _mm_clflush(b + CMD + 4 * CMD_SEQ_END);
        _mm_mfence();
    };
    auto done = [&](const phase& p, int ms) {
        const auto t0 = clk::now();
        for (size_t s : p.sent) {
            volatile uint32_t* w = (volatile uint32_t*)(b + s);
            for (;;) {
                _mm_clflush((const void*)w);
                _mm_mfence();
                if (*w != SENT) break;
                if (us_of(clk::now() - t0) > ms * 1000.0) {
                    std::printf("phase %u timeout; sentinels:", seq_no);
                    for (size_t q : p.sent) { _mm_clflush(b + q); _mm_mfence(); std::printf(" %d", *(volatile uint32_t*)(b + q) != SENT); }
                    std::printf("\n");
                    return false;
                }
            }
        }
        return true;
    };
    auto start = [&](xrt::run& run) {
        cw[CMD_SEQ] = cw[CMD_SEQ_END] = 0;
        flush(b + CMD, UNIT);
        seq_no = 0;
        run.start();
    };
    if ((dense.e.size() > MAX_E) || experts.e.size() > MAX_E) return 3;

    clear_y();
    flush(b, IO);
    xrt::run run = a_pst.create_run(io, dummy);
    start(run);
    int bad = 0;
    std::vector<double> t_d, t_r, t_e;
    // a phase that does not end: the run is stalled; hold its context past the driver's timeout (wait_run)
    auto fail = [&](xrt::run& r) {
        // what reached DDR: the top-k ids, then per channel the expert y units written (of 16) and the last's word 95
        flush(b + RY, CAP_Y - RY);
        std::printf("top-k ids:");
        for (int k = 0; k < 8; k++) std::printf(" %d", ((int*)(b + TY))[k]);
        std::printf("\nexpert units:");
        for (int c = 0; c < 16; c++) {
            int n = 0;
            for (int u = 0; u < 16; u++) n += *(uint32_t*)(b + EY + ((size_t)c * 16 + u) * Y_UNIT * 4) != 0x7FC00000u;
            std::printf(" %d", n);
        }
        std::printf("\n");
        phase end;
        end.kind = K_END_SINK;
        issue(end);
        std::printf("end sink: %s\n", wait_run(r, 3000) == ERT_CMD_STATE_COMPLETED ? "run ended" : "run still stalled");
        return 2;
    };
    for (int it = 0; it < iters; it++) {
        auto t0 = clk::now();
        issue(dense);
        if (!done(dense, 300)) return fail(run);
        t_d.push_back(us_of(clk::now() - t0));
        if (it == 0) std::printf("dense phase ok (%.1f us)\n", t_d[0]);
        if (stage == 3) {
            phase end;
            end.kind = K_END_SINK;
            issue(end);
            if (wait_run(run, 2000) != ERT_CMD_STATE_COMPLETED) return 2;
            flush(b + RY, CAP_Y - RY);
            const int bd = compare("dense", false);
            std::printf("stage 3: dense %s\n", bd ? "differs" : "bit-exact");
            return bd ? 1 : 0;
        }
        t0 = clk::now();
        issue(router);
        if (!done(router, 300)) return fail(run);
        t_r.push_back(us_of(clk::now() - t0));
        if (it == 0) std::printf("router phase ok (%.1f us)\n", t_r[0]);
        if (stage == 4) {
            phase end;
            end.kind = K_END_SINK;
            issue(end);
            if (wait_run(run, 2000) != ERT_CMD_STATE_COMPLETED) return 2;
            flush(b + RY, CAP_Y - RY);
            int bd = 0;
            for (int c = 0; c < 16; c++) bd += memcmp(b + RY + c * Y_UNIT * 4, ref.data() + RY + c * Y_UNIT * 4, 64) != 0;
            std::printf("stage 4: router %s\n", bd ? "differs" : "bit-exact");
            return bd ? 1 : 0;
        }
        t0 = clk::now();
        issue(experts);
        if (!done(experts, 300)) return fail(run);
        t_e.push_back(us_of(clk::now() - t0));
        flush(b + RY, CAP_Y - RY);
        bad += compare("persist");
        clear_y();   // stale y of this iteration must not pass the next one's compare
    }
    // the end: K_END_SINK once the last phase's sentinels are in. (K_END, the token on one channel's y, is not an end:
    // the run completes with that channel and the other columns' transfers in flight never finish.)
    bool ok = true;
    {
        phase end;
        end.kind = K_END_SINK;
        issue(end);
        if (wait_run(run, 2000) != ERT_CMD_STATE_COMPLETED) return 2;
    }
    // regular runs, the same phases timed (state spin, as the engine's exec)
    auto timed = [&](std::function<xrt::run()> mk, std::vector<double>& v) {
        xrt::run r = mk();
        for (int it = 0; it < iters; it++) {
            const auto t0 = clk::now();
            r.start();
            while (r.state() != ERT_CMD_STATE_COMPLETED) {}
            v.push_back(us_of(clk::now() - t0));
        }
    };
    std::vector<double> r_d, r_m;
    timed([&] { return a_dense.create_run(io, wd); }, r_d);
    timed([&] { return a_moe.create_run(io, rw, gu, dn); }, r_m);
    auto p50 = [](std::vector<double> v) { std::sort(v.begin(), v.end()); return v.empty() ? 0.0 : v[v.size() / 2]; };
    std::printf("persist p50: dense %.1f us, router %.1f us, experts %.1f us (router + experts %.1f)\n", p50(t_d), p50(t_r), p50(t_e), p50(t_r) + p50(t_e));
    std::printf("per run p50: dense %.1f us, moe %.1f us\n", p50(r_d), p50(r_m));

    // K_END_SINK on a new run (the sequence number starts over), then the watchdog on another
    {
        xrt::run r2 = a_pst.create_run(io, dummy);
        start(r2);
        issue(router);
        ok &= done(router, 300);
        phase end;
        end.kind = K_END_SINK;
        issue(end);
        const auto t0 = clk::now();
        if (wait_run(r2, 2000) != ERT_CMD_STATE_COMPLETED) return 2;
        std::printf("K_END_SINK: run ended %.1f us after the command\n", us_of(clk::now() - t0));
    }
    {
        xrt::run r3 = a_pst.create_run(io, dummy);
        const auto t0 = clk::now();
        start(r3);
        if (wait_run(r3, 5000) != ERT_CMD_STATE_COMPLETED) return 2;
        std::printf("watchdog (%d idle polls): run ended after %.1f ms\n", idle, us_of(clk::now() - t0) / 1e3);
    }
    ok &= bad == 0;
    std::printf("persist %d iters: %d mismatches: %s\n", iters, bad, ok ? "PASSED" : "FAILED");
    return ok ? 0 : 1;
}

int main(int argc, char** argv) {
    const std::string mode = argc > 1 ? argv[1] : "sink";
    if (mode == "persist") return persist_test(argc > 2 ? std::atoi(argv[2]) : 20, argc > 3 ? std::atoi(argv[3]) : 60000);
    if (mode == "cmd") return cmd_probe(argc > 2 ? std::atoi(argv[2]) : 100, argc > 3 ? std::atoi(argv[3]) : 200, argc > 4 ? std::atoi(argv[4]) : 100000);
    if (mode == "moe") return moe_test(argc > 2 ? std::atoi(argv[2]) : 20);
    if (mode == "route") return route(argc > 2 ? std::atoi(argv[2]) : 100, argc > 3 ? std::atoi(argv[3]) : 10, argc > 4 ? std::atoi(argv[4]) : 0, argc > 5 ? std::atoi(argv[5]) : 1);
    if (mode == "gemv4" || mode == "gemv8" || mode == "dot" || mode == "sink") return stream_test(mode, argc, argv);
    std::printf("modes: sink gemv4 gemv8 dot moe route\n");
    return 3;
}
