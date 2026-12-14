// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.
//
// Stand-alone tests of the Qwen4-35B-A3B verify overlay's stream cores (kernel/decode_core.cc, 8 tokens) and hub.
//   run.exe sink [channels] [units] [tasks] [iters]   shim -> core stream bandwidth
//   run.exe proj8 [channels] [groups] [nc] [nb] [tasks] [iters]   Q8_0 projection of 8 tokens vs an fp64 reference, and its speed
//   run.exe expert8 [iters]   one expert per column (Q4_K, both halves) for 8 tokens vs an fp64 reference
//   run.exe route [units] [iters] [debug] [rounds]   the hub points the 16 streams (probe)
//   run.exe cmd [K] [gap_us] [max_polls]   the hub's command poll through core (0, 4)
// Channel c is shim MM2S (c / 8) of column c % 8, feeding core (c % 8, 3 + c / 8).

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

// hub core (kernel/hub.cc, iron/verify_aie.py)
static const npu_tiles HUB = get_tile(5, 0);
static constexpr uint32_t HUB_ARGS = 0xF200, HUB_START_LOCK = 0x1F000 + 16 * 10, SHIM_BD = 4, BASE_BD = 15;

// The hub picks the streams: every channel holds two sink tasks (A, B: different bytes); the hub points the 16
// channels at A or B (its extra offset) and pushes them. run.exe route [units] [iters]
static int route(int n, int iters, int dbg, int R) {
    const int C = getenv("DEC_ROWS") && atoi(getenv("DEC_ROWS")) == 1 ? 8 : 16;   // 8: the debug build, hub trace on
    const bool tr_on = C == 8;
    const int trw = getenv("TRW") ? atoi(getenv("TRW")) : 32;   // trace words; with TRW set, wait on the trace only
    const size_t task = (size_t)(1 + n) * UNIT, stride = 2 * task;
    xrt::device dev(0);
    npu_xclbin_manager mgr(npu_device::device_npu2, &dev, false);
    npu_app_manager* am = mgr.register_xclbin("build/xclbins/verify.xclbin");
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
    return mgr->register_xclbin("build/xclbins/verify.xclbin")->create_app();
}

static constexpr int OP_PROJ8 = 8, OP_EXPERT8 = 10, TOK = 8;
static constexpr int D = 2048;
static constexpr size_t GU_HALF = (size_t)8 * 8 * 2 * UNIT, DN_HALF = (size_t)16 * 2 * 2 * UNIT;   // bytes per expert half

// One expert (fp64 from bf16 x): gate / up rows from its two gate_up halves ([g 8][cb 8][gate, up]), h = silu(gate) up
// rounded to bf16 as the cores do, then the down rows ([g 16][cb 2][2 blocks]): z[D]
static void ref_expert(double* z, const uint8_t* const gu[2], const uint8_t* const dn[2], const float* x) {
    std::vector<double> gr(64);
    std::vector<float> h(512);
    for (int half = 0; half < 2; half++)
        for (int g = 0; g < 8; g++) {
            ref_group(gr.data(), gu[half] + (size_t)g * 16 * UNIT, 8, 2, true, x);
            for (int i = 0; i < 32; i++) {
                const float gv = (float)gr[i], uv = (float)gr[32 + i];
                h[256 * half + 32 * g + i] = bf2f(f2bf(gv * uv / (1.0f + std::exp(-gv))));
            }
        }
    for (int half = 0; half < 2; half++)
        for (int g = 0; g < 16; g++) ref_group(z + 1024 * half + 64 * g, dn[half] + (size_t)g * 4 * UNIT, 2, 2, true, h.data());
}

// x of the 8 tokens into a header (bf16, [64-column chunk][token 8][64] from X_OFF on), xr = what the reference uses
// ([token][ncols])
static void put_x8(uint8_t* hdr, float* xr, int ncols) {
    uint16_t* x = (uint16_t*)(hdr + X_OFF);
    for (int m = 0; m < TOK; m++)
        for (int col = 0; col < ncols; col++) {
            const uint16_t v = f2bf((float)nrand());
            x[((col / 64) * TOK + m) * 64 + col % 64] = v;
            xr[(size_t)m * ncols + col] = bf2f(v);
        }
}

// Per channel T tasks, each a header unit (+ the 8 tokens' x) and its weight units; the sequence issues every channel's
// tasks at once (one MM2S BD for all T tasks of a channel, one S2MM for their y units). Checks y against an fp64
// reference per token.
//   run.exe proj8 [channels] [groups] [nc] [nb] [tasks] [iters]   OP_PROJ8 (PK=1, T 1: packed Q8_0 by a strided BD)
//   run.exe expert8 [iters] [tasks]                                 OP_EXPERT8: column j runs expert j, its two halves
//   run.exe sink [channels] [units] [tasks] [iters]                 stream bandwidth (OP_SINK)
static int stream_test(const std::string& mode, int argc, char** argv) {
    auto arg = [&](int i, int d) { return argc > i ? std::atoi(argv[i]) : d; };
    const bool p8 = mode == "proj8", e8 = mode == "expert8";
    int C = 16, G = 0, nc = 0, nb = 0, n = 0, T = 1, iters, ncols = 0;
    int x_units, task_units, y_units;
    if (p8) {
        C = arg(2, 16); G = arg(3, 4); nc = arg(4, 8); nb = arg(5, 4); T = arg(6, 1); iters = arg(7, 20);
        if (nc > 16 || nb < 1 || nb > 6) { std::printf("nc <= 16, nb 1..6\n"); return 3; }
        ncols = nc * 256;
        x_units = (X_OFF + ncols * 2 * TOK + UNIT - 1) / UNIT;
        task_units = x_units + G * nc * nb;
        y_units = TOK * G;
    } else if (e8) {
        iters = arg(2, 20); T = arg(3, 1);
        ncols = D;
        x_units = (X_OFF + ncols * 2 * TOK + UNIT - 1) / UNIT;
        task_units = x_units + (int)((GU_HALF + DN_HALF) / UNIT);
        y_units = 16 * 6;
    } else {
        C = arg(2, 16); n = arg(3, 2000); T = arg(4, 1); iters = arg(5, 20);
        x_units = 1; task_units = 1 + n; y_units = 1;
    }
    const size_t ch_bytes = (size_t)T * task_units * UNIT;
    // PK (proj8, T 1): the weights as packed Q8_0 half blocks (header word 0 | 0x100). PK=1: read from their padded
    // units by a strided BD (the engine's way); PK=2: from a host-packed copy, linear
    const int PK = p8 && T == 1 && getenv("PK") ? atoi(getenv("PK")) : 0;
    const size_t nblk = (size_t)G * nc * nb;
    const size_t pk_units = (nblk * 4352 + UNIT - 1) / UNIT, pk_ch = (pk_units + 2) * UNIT;

    xrt::device dev(0);
    npu_xclbin_manager* mgr;
    npu_app app = open_app(dev, mgr);
    buffer<uint8_t> in = app.create_bo_buffer<uint8_t>(ch_bytes * C + (PK ? pk_ch * C : 0));
    buffer<float> out = app.create_bo_buffer<float>((size_t)C * T * y_units * Y_UNIT);

    // the x the reference uses: per task [token][ncols] (expert8: per column, both channels share it)
    std::vector<float> xf((size_t)C * T * TOK * std::max(ncols, 1));
    for (int c = 0; c < C; c++)
        for (int t = 0; t < T; t++) {
            uint8_t* p = in.data() + c * ch_bytes + (size_t)t * task_units * UNIT;
            memset(p, 0, (size_t)x_units * UNIT);
            int* h = (int*)p;
            float* xr = xf.data() + ((size_t)c * T + t) * TOK * ncols;
            uint8_t* w = p + (size_t)x_units * UNIT;
            if (p8) {
                h[0] = OP_PROJ8; h[1] = G; h[2] = nc; h[3] = nb;
                put_x8(p, xr, ncols);
                fill_q8(w, nblk);
                if (PK) h[0] |= 0x100;
                if (PK == 2)
                    for (size_t i = 0; i < nblk; i++) memcpy(in.data() + ch_bytes * C + c * pk_ch + i * 4352, w + i * UNIT, 4352);
            } else if (e8 && t > 0) {
                memcpy(p, in.data() + c * ch_bytes, (size_t)task_units * UNIT);
                memcpy(xr, xr - (size_t)t * TOK * ncols, sizeof(float) * TOK * ncols);
            } else if (e8) {
                h[0] = OP_EXPERT8;
                            if (c < 8) put_x8(p, xr, ncols);
                else {
                    memcpy(p, in.data() + (c - 8) * ch_bytes, (size_t)x_units * UNIT);
                    memcpy(xr, xf.data() + (size_t)(c - 8) * T * TOK * ncols, sizeof(float) * TOK * ncols);
                }
                fill_q4k(w, (GU_HALF + DN_HALF) / UNIT);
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
    xrt::run pre = app.create_run(in, out);
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; i++) { pre.start(); pre.wait(); }
    const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / std::max(iters, 1);
    out.sync_from_device();
    const double bytes = (double)ch_bytes * C, wbytes = (double)C * T * (task_units - x_units) * UNIT * (PK ? 4352.0 / UNIT : 1.0);
    std::printf("%s C=%d task_units=%d T=%d: %.1f us/run, %.2f GB/s streamed, %.2f GB/s of weights\n", mode.c_str(), C, task_units, T, us,
                bytes / us / 1e3, wbytes / us / 1e3);

    if (!p8 && !e8) {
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
    auto acc = [&](double yv, double rv, double scale, bool show, int i) {
        const double e = yv - rv;
        err2 += e * e; ref2 += rv * rv; cross += e * rv;
        max_rel = std::max(max_rel, std::fabs(e) / scale);
        if (show) std::printf("y[%d] npu %.6f ref %.6f\n", i, yv, rv);
    };
    if (p8) {
        const int per = 16 * nb;
        std::vector<double> ref(per);
        for (int c = 0; c < C; c++)
            for (int t = 0; t < T; t++) {
                const uint8_t* w = in.data() + c * ch_bytes + ((size_t)t * task_units + x_units) * UNIT;
                const float* xr = xf.data() + ((size_t)c * T + t) * TOK * ncols;
                const float* y = out.data() + ((size_t)c * T + t) * y_units * Y_UNIT;
                for (int g = 0; g < G; g++)
                    for (int m = 0; m < TOK; m++) {
                        ref_group(ref.data(), w + (size_t)g * nc * nb * UNIT, nc, nb, false, xr + (size_t)m * ncols);
                        double scale = 0;
                        for (int i = 0; i < per; i++) scale = std::max(scale, std::fabs(ref[i]));
                        for (int i = 0; i < per; i++) acc(y[(g * TOK + m) * Y_UNIT + i], ref[i], scale, c == 0 && t == 0 && g == 0 && i < 2 && m < 2, i);
                    }
            }
    } else {
        std::vector<double> z(D);
        for (int j = 0; j < 8; j++) {
            const uint8_t* gu[2] = {in.data() + j * ch_bytes + (size_t)x_units * UNIT, in.data() + (j + 8) * ch_bytes + (size_t)x_units * UNIT};
            const uint8_t* dn[2] = {gu[0] + GU_HALF, gu[1] + GU_HALF};
            for (int m = 0; m < TOK; m++) {
                ref_expert(z.data(), gu, dn, xf.data() + (size_t)j * T * TOK * ncols + (size_t)m * ncols);
                double scale = 0;
                for (int i = 0; i < D; i++) scale = std::max(scale, std::fabs(z[i]));
                for (int r = 0; r < 2; r++)
                for (int t = 0; t < T; t++) {
                    const float* y = out.data() + ((size_t)(j + 8 * r) * T + t) * y_units * Y_UNIT;
                    for (int g = 0; g < 16; g++)
                        for (int i = 0; i < 64; i++) {
                            const int row = 1024 * r + 64 * g + i, s = 4 * (i >> 5) + 2 * ((i >> 4) & 1) + (i & 1);
                            acc(y[g * 6 * Y_UNIT + 64 * s + 8 * ((i >> 1) & 7) + m], z[row], scale, t == 0 && j == 0 && m < 2 && g == 0 && i < 2, row);
                        }
                }
            }
        }
    }
    const double rel = std::sqrt(err2 / ref2);
    // x (and h) as int8 tiles with per-token scales, Q4_K sums in int32 then one bf16 rounding per group of 8: ~1e-3 to 3e-3 per product
    const double tol = 1e-2;
    std::printf("%s rel rms err %.3e (scale bias %+.2e), max err / max |y| %.3e: %s\n", mode.c_str(), rel, cross / ref2, max_rel,
                rel < tol ? "PASSED" : "FAILED");
    return rel < tol ? 0 : 1;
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

int main(int argc, char** argv) {
    const std::string mode = argc > 1 ? argv[1] : "sink";
    if (mode == "cmd") return cmd_probe(argc > 2 ? std::atoi(argv[2]) : 100, argc > 3 ? std::atoi(argv[3]) : 200, argc > 4 ? std::atoi(argv[4]) : 100000);
    if (mode == "route") return route(argc > 2 ? std::atoi(argv[2]) : 100, argc > 3 ? std::atoi(argv[3]) : 10, argc > 4 ? std::atoi(argv[4]) : 0, argc > 5 ? std::atoi(argv[5]) : 1);
    if (mode == "proj8" || mode == "expert8" || mode == "sink") return stream_test(mode, argc, argv);
    std::printf("modes: sink proj8 expert8 route cmd\n");
    return 3;
}
