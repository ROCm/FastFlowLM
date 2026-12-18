// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file dflash2_lmhead.cpp
/// \brief see dflash2_lmhead.hpp. Layout and shim sequence: FLM_Xclbin/Inkling2/lm_head8 (x = [hi tiles][lo tiles], a tile =
///        [token 8][exponent byte + 8 int8], hi = bfp(bf16(x)), lo = bfp(bf16(x - hi)); y bf16 [round][col][core][row tile 4][token 8][row 8])
#include "dflash2_lmhead.hpp"
#include "npu_utils/runtime_wait.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <thread>

#include "dflash2_draft.hpp"

namespace dflash2 {
namespace {
static_assert(dflash2::D == inkling2_host::D);
constexpr int COLS = 8, M_PER_ROUND = 1024, ROWS = inkling2_host::VOCAB_PAD, ROUNDS = (ROWS + 1023) / 1024;
constexpr int KB = D / 256, BLK = 8704, X_PKT_ID = 0, W_PKT_ID = 1, NO_PKT = -1, LOOKAHEAD = 3, TOK = 8;
constexpr size_t COL_BYTES = (size_t)4 * KB * BLK, XT = (size_t)D / 8 * 72;
constexpr npu_tiles IT[COLS] = {IT0, IT1, IT2, IT3, IT4, IT5, IT6, IT7};
static_assert(ROUNDS * 1024 >= ROWS);

float bf2f(uint16_t v) { uint32_t u = (uint32_t)v << 16; float f; std::memcpy(&f, &u, 4); return f; }
uint16_t f2bf(float f) { uint32_t u; std::memcpy(&u, &f, 4); u += 0x7FFF + ((u >> 16) & 1); return (uint16_t)(u >> 16); }

void bfp_enc8(uint8_t* out, const uint16_t* v) {
    int ex[8], mx = 0;
    for (int i = 0; i < 8; i++) { ex[i] = (v[i] >> 7) & 0xFF; if (ex[i] > mx) mx = ex[i]; }
    out[0] = (uint8_t)mx;
    for (int i = 0; i < 8; i++) {
        int32_t mag = (int32_t)(((uint32_t)v[i] & 0x7Fu) << 16);
        if (ex[i]) mag |= 0x800000;
        const int32_t sg = (v[i] & 0x8000u) ? -mag : mag;
        int sh = 17 + mx - ex[i]; if (sh > 31) sh = 31;
        int32_t q = sg >> sh;
        const int32_t rem = sg - (int32_t)((uint32_t)q << sh), half = 1 << (sh - 1);
        if (rem > half || (rem == half && (q & 1))) q++;
        if (q > 127) q = 127;
        out[1 + i] = (uint8_t)(int8_t)q;
    }
}
void bfp_dec8(float* d, const uint8_t* b) {
    for (int i = 0; i < 8; i++) d[i] = std::ldexp((float)(int8_t)b[1 + i], (int)b[0] - 133);
}

ert_cmd_state wait_run(xrt::run& run, int ms) {
    ert_cmd_state st = ERT_CMD_STATE_TIMEOUT;
    try { st = run.wait(std::chrono::milliseconds(ms)); } catch (const std::exception& e) { std::fprintf(stderr, "dflash2 lm_head8: wait: %s\n", e.what()); }
    if (st != ERT_CMD_STATE_COMPLETED) {
        if (FILE* f = std::getenv("INKLING2_SUSPECT_FILE") ? std::fopen(std::getenv("INKLING2_SUSPECT_FILE"), "w") : nullptr) {
            std::fprintf(f, "dflash2 lm_head8 run state %d\n", (int)st);
            std::fclose(f);
        }
        std::fprintf(stderr, "dflash2 lm_head8: RUN DID NOT COMPLETE (state %d): holding the context 90 s\n", (int)st);
        std::this_thread::sleep_for(std::chrono::seconds(90));
        try { st = run.wait(std::chrono::milliseconds(1)); } catch (...) {}
    }
    return st;
}
}  // namespace

struct npu_lm_head8::impl {
    npu_app_manager* am = nullptr;
    npu_app app;
    buffer<uint8_t> wb, xb;
    buffer<uint16_t> y;
    inkling2_launch ll;
    bool guest = false;
    double secs = 0, dev = 0;
    long long nruns = 0;
};

npu_lm_head8::npu_lm_head8(npu_xclbin_manager* npu, const std::string& xclbin, const std::string& switches, const inkling2_host::qmat& q)
    : npu_lm_head8(npu, xclbin, q) {
    impl& s = *p_;
    s.ll.names = {"cold_dec", "dec_then_lmh", "lmh_then_dec"};
    s.ll.load_file(switches, s.am->get_device(), s.am->get_context(), s.am->get_kernel_name());
    s.guest = true;
}

npu_lm_head8::npu_lm_head8(npu_xclbin_manager* npu, const std::string& xclbin, const inkling2_host::qmat& q) : p_(new impl) {
    impl& s = *p_;
    if (q.fmt != inkling2_host::qfmt::q80 || q.K != D || q.N != ROWS) throw std::runtime_error("dflash2 lm_head8: need Q8_0 [VOCAB_PAD] x D");
    s.am = npu->register_xclbin(xclbin);
    s.app = s.am->create_app();
    const size_t wbytes = (size_t)ROUNDS * COLS * COL_BYTES;
    s.wb = s.app.create_bo_buffer<uint8_t>(wbytes);
    s.y = s.app.create_bo_buffer<uint16_t>((size_t)ROUNDS * 8192);
    s.xb = s.app.create_bo_buffer<uint8_t>(2 * XT);
    std::memset(s.y.data(), 0xFF, s.y.size() * 2);
    std::memset(s.xb.data(), 0, s.xb.size());
    // the q4nx Q8_0 block (32 rows x 256 columns, 8704 B) is the kernel's block: per round, per column, stream a (row blocks
    // 0, 1 of the column's 4), stream b (2, 3), column block by column block with the two row blocks together
    // the q4nx block stores q column-major ([k 256][row 32]); the 8-token kernel wants 8 x 8 tiles [row tile 4][k8 tile 32][row 8][k 8]
    // (scales [group 8][row 32] bf16 are the same)
    const int rb_all = ROUNDS * 32, rb_real = q.row_blocks(), cbs = q.col_blocks();
    const size_t per_round_col = (size_t)2 * cbs * 2;   // blocks of a column's stream a + b
    (void)per_round_col;
#pragma omp parallel for schedule(static)
    for (int r4 = 0; r4 < rb_all / 4; r4++) {
        uint8_t* d = s.wb.data() + (size_t)r4 * 4 * cbs * BLK;
        const int r = 4 * r4;
        for (int half = 0; half < 2; half++)
            for (int c = 0; c < cbs; c++)
                for (int i = 0; i < 2; i++, d += BLK) {
                    const int rb = r + 2 * half + i;
                    if (rb >= rb_real) { std::memset(d, 0, BLK); continue; }
                    const uint8_t* src = q.block(rb, c);
                    std::memcpy(d, src, 512);
                    const int8_t* qo = (const int8_t*)(src + 512);
                    int8_t* qn = (int8_t*)(d + 512);
                    for (int rt = 0; rt < 4; rt++)
                        for (int kt = 0; kt < 32; kt++)
                            for (int ri = 0; ri < 8; ri++)
                                for (int k = 0; k < 8; k++) qn[((rt * 32 + kt) * 8 + ri) * 8 + k] = qo[(kt * 8 + k) * 32 + rt * 8 + ri];
                }
    }
    s.wb.sync_to_device();
    s.xb.sync_to_device();
    constexpr int y_arg = 0, x_arg = 2, w_arg = 1;
    const uint32_t W_PER_COL = COL_BYTES / 2, W_PER_ROUND = W_PER_COL * COLS, W_PER_STREAM = W_PER_COL / 2;
    npu_sequence* seq = s.app.seq();
    seq->clear_cmds();
    seq->npu_dma_memcpy_nd(1, x_arg, MM2S, IT[0], npu_bd_id(0), it_channel_0, {0, 0, 0, 0}, {1, 1, 1, (uint32_t)(2 * XT)}, {0, 0, 0, 1}, X_PKT_ID, 0, false, aggressive_cache);
    for (int st = 0; st < ROUNDS; st++) {
        const int r = st;
        const int bo = (st % (LOOKAHEAD + 1)) * 3;
        const npu_bd_id bd_y = npu_bd_id(1 + bo), bd_wa = npu_bd_id(2 + bo), bd_wb = npu_bd_id(3 + bo);
        for (int col = 0; col < COLS; col++) {
            const uint32_t wo = (uint32_t)r * W_PER_ROUND + col * W_PER_COL, yo = r * 8192 + col * 1024;
            seq->npu_dma_memcpy_nd(2, y_arg, S2MM, IT[col], bd_y, it_channel_0, {0, 0, 0, yo}, {1, 1, 1, 1024u}, {0, 0, 0, 1}, NO_PKT, 0, true, aggressive_cache);
            seq->npu_dma_memcpy_nd(2, w_arg, MM2S, IT[col], bd_wa, it_channel_1, {0, 0, 0, wo}, {1, 1, 1, W_PER_STREAM}, {0, 0, 0, 1}, NO_PKT, 0, false, aggressive_cache);
            seq->npu_dma_memcpy_nd(2, w_arg, MM2S, IT[col], bd_wb, it_channel_0, {0, 0, 0, wo + W_PER_STREAM}, {1, 1, 1, W_PER_STREAM}, {0, 0, 0, 1},
                                   col == 0 ? W_PKT_ID : NO_PKT, 0, false, aggressive_cache);
            if (st > LOOKAHEAD - 1) seq->npu_dma_wait(IT[col], S2MM, it_channel_0);
        }
    }
    for (int col = 0; col < COLS; col++)
        for (int i = 0; i < std::min(LOOKAHEAD, ROUNDS); i++) seq->npu_dma_wait(IT[col], S2MM, it_channel_0);
    seq->cmds2seq();
}
npu_lm_head8::~npu_lm_head8() = default;
double npu_lm_head8::seconds() const { return p_->secs; }
double npu_lm_head8::seconds_dev() const { return p_->dev; }
long long npu_lm_head8::runs() const { return p_->nruns; }
double npu_lm_head8::weight_bytes() const { return (double)p_->nruns * ROUNDS * COLS * COL_BYTES; }

void npu_lm_head8::run(const float* hn, int T, float* logits, size_t ld) {
    impl& s = *p_;
    if (T < 1 || T > TOK) throw std::runtime_error("dflash2 lm_head8: T must be 1 .. 8");
    const auto t0 = std::chrono::steady_clock::now();
    std::memset(s.xb.data(), 0, s.xb.size());
    for (int kt = 0; kt < D / 8; kt++)
        for (int t = 0; t < T; t++) {
            uint16_t b[8];
            float dh[8];
            const float* xs = hn + (size_t)t * D + 8 * kt;
            for (int i = 0; i < 8; i++) b[i] = f2bf(xs[i]);
            bfp_enc8(s.xb.data() + (size_t)kt * 72 + t * 9, b);
            bfp_dec8(dh, s.xb.data() + (size_t)kt * 72 + t * 9);
            for (int i = 0; i < 8; i++) b[i] = f2bf(xs[i] - dh[i]);
            bfp_enc8(s.xb.data() + XT + (size_t)kt * 72 + t * 9, b);
        }
    s.xb.sync_to_device();
    const auto t1 = std::chrono::steady_clock::now();
    xrt::run run = s.app.create_run(s.y, s.wb, s.xb);
    if (s.guest) {
        xrt::runlist rl = s.am->create_runlist();
        rl.add(s.ll.make_run("cold_dec"));
        rl.add(s.ll.make_run("dec_then_lmh"));
        rl.add(run);
        rl.add(s.ll.make_run("lmh_then_dec"));
        rl.execute();
        std::cv_status cs = std::cv_status::timeout;
        try { cs = rl.wait(std::chrono::milliseconds(5000)); } catch (const std::exception& e) { std::fprintf(stderr, "dflash2 lm_head8: window: %s\n", e.what()); }
        if (cs != std::cv_status::no_timeout) {
            if (FILE* f = std::getenv("INKLING2_SUSPECT_FILE") ? std::fopen(std::getenv("INKLING2_SUSPECT_FILE"), "w") : nullptr) { std::fprintf(f, "dflash2 lm_head8 window did not complete\n"); std::fclose(f); }
            std::fprintf(stderr, "dflash2 lm_head8: WINDOW DID NOT COMPLETE: holding the context 90 s\n");
            std::this_thread::sleep_for(std::chrono::seconds(90));
            throw std::runtime_error("dflash2 lm_head8: window did not complete");
        }
    } else {
    run.start();
    if (wait_run(run, 5000) != ERT_CMD_STATE_COMPLETED) {
        flm::npu::release_failed_run(run);   // freeing a run still in progress aborts the process (XRT)
        throw std::runtime_error("dflash2 lm_head8: run did not complete");
    }
    }
    s.y.sync_from_device();
    const auto t2 = std::chrono::steady_clock::now();
    const uint16_t* y = s.y.data();
    const int nreal = std::min(ROWS, VOCAB);
#pragma omp parallel for schedule(static)
    for (int row = 0; row < nreal; row++) {
        const int r = row / M_PER_ROUND, col = (row % M_PER_ROUND) / 128, core = (row % 128) / 32, rt = (row % 32) / 8, ri = row % 8;
        const uint16_t* yp = y + (size_t)r * 8192 + col * 1024 + core * 256 + rt * 64 + ri;
        for (int t = 0; t < T; t++) logits[(size_t)t * ld + row] = bf2f(yp[t * 8]);
    }
    s.dev += std::chrono::duration<double>(t2 - t1).count();
    s.secs += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    s.nruns++;
}

}  // namespace dflash2
