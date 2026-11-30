// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file inkling2_lmh8.cpp
/// \brief see inkling2_lmh8.hpp. Layout and shim sequence: FLM_Xclbin/Inkling2/lm_head8 (x = [hi tiles][lo tiles], a tile =
///        [token 8][exponent byte + 8 int8], hi = bfp(bf16(x)), lo = bfp(bf16(x - hi)); y bf16 [round][col][core][row tile 4]
///        [token 8][row 8])
#include "inkling2_lmh8.hpp"

#if !defined(FLM_USE_HRX)
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <thread>
#include <vector>

#include "inkling2_launch.hpp"
#include "inkling2_pool.hpp"

namespace {
using namespace inkling2_host;
constexpr int COLS = 8, M_PER_ROUND = 1024, ROWS = VOCAB_PAD, ROUNDS = (ROWS + 1023) / 1024;
constexpr int KB = D / 256, BLK = 8704, X_PKT_ID = 0, W_PKT_ID = 1, NO_PKT = -1, LOOKAHEAD = 3, TOK = 8;
constexpr size_t COL_BYTES = (size_t)4 * KB * BLK, XT = (size_t)D / 8 * 72;
constexpr npu_tiles IT[COLS] = {IT0, IT1, IT2, IT3, IT4, IT5, IT6, IT7};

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
}  // namespace

struct inkling2_lmh8::impl {
    npu_app_manager* am = nullptr;
    npu_app app;
    buffer<uint8_t> wb, xb;
    buffer<uint16_t> y;
    inkling2_launch ll;
    xrt::run guest;
    xrt::runlist rl;
    int T = 0;
    std::chrono::steady_clock::time_point t0;
    std::vector<float> cap;   // SOFTCAP tanh(y / SOFTCAP) per bf16 bit pattern (y is bf16: a table, same values as the formula)
};

inkling2_lmh8::inkling2_lmh8(npu_xclbin_manager* npu, const std::string& xclbin, const std::string& switches, const qmat& q) : p_(new impl) {
    impl& s = *p_;
    if (q.fmt != qfmt::q80 || q.K != D || q.N != ROWS) throw std::runtime_error("inkling2 lmh8: need Q8_0 [VOCAB_PAD] x D");
    s.am = npu->register_xclbin(xclbin);
    s.app = s.am->create_app();
    const size_t wbytes = (size_t)ROUNDS * COLS * COL_BYTES;
    s.wb = s.app.create_bo_buffer<uint8_t>(wbytes);
    s.y = s.app.create_bo_buffer<uint16_t>((size_t)ROUNDS * 8192);
    s.xb = s.app.create_bo_buffer<uint8_t>(2 * XT);
    s.cap.resize(65536);
    for (int u = 0; u < 65536; u++) s.cap[u] = SOFTCAP * std::tanh(bf2f((uint16_t)u) / SOFTCAP);
    std::memset(s.y.data(), 0xFF, s.y.size() * 2);
    std::memset(s.xb.data(), 0, s.xb.size());
    // the q4nx Q8_0 block (32 rows x 256 columns, 8704 B): per round, per column, stream a (row blocks 0, 1 of the column's 4),
    // stream b (2, 3), column block by column block with the two row blocks together; its q is column-major ([k 256][row 32]),
    // the 8-token kernel wants 8 x 8 tiles [row tile 4][k8 tile 32][row 8][k 8] (scales [group 8][row 32] bf16 are the same)
    const int rb_all = ROUNDS * 32, rb_real = q.row_blocks(), cbs = q.col_blocks();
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
    s.ll.names = {"cold_dec", "dec_then_lmh", "lmh_then_dec"};
    s.ll.load_file(switches, s.am->get_device(), s.am->get_context(), s.am->get_kernel_name());
    s.guest = s.app.create_run(s.y, s.wb, s.xb);
}

inkling2_lmh8::~inkling2_lmh8() = default;

void inkling2_lmh8::start(const uint16_t* x, int T, size_t ld) {
    impl& s = *p_;
    if (T < 1 || T > TOK) throw std::runtime_error("inkling2 lmh8: T must be 1 .. 8");
    s.t0 = std::chrono::steady_clock::now();
    s.T = T;
    std::memset(s.xb.data(), 0, s.xb.size());
    inkling2_pool::for_static(D / 8, [&](int64_t kt) {
        for (int t = 0; t < T; t++) {
            uint16_t b[8];
            float dh[8];
            const uint16_t* xs = x + (size_t)t * ld + 8 * kt;
            bfp_enc8(s.xb.data() + (size_t)kt * 72 + t * 9, xs);
            bfp_dec8(dh, s.xb.data() + (size_t)kt * 72 + t * 9);
            for (int i = 0; i < 8; i++) b[i] = f2bf(bf2f(xs[i]) - dh[i]);
            bfp_enc8(s.xb.data() + XT + (size_t)kt * 72 + t * 9, b);
        }
    });
    s.xb.sync_to_device();
    const auto t1 = std::chrono::steady_clock::now();
    t_x += std::chrono::duration<double>(t1 - s.t0).count();
    s.rl = s.am->create_runlist();
    s.rl.add(s.ll.make_run("cold_dec"));
    s.rl.add(s.ll.make_run("dec_then_lmh"));
    s.rl.add(s.guest);
    s.rl.add(s.ll.make_run("lmh_then_dec"));
    s.rl.execute();
}

void inkling2_lmh8::finish(float* logits, size_t ld) {
    impl& s = *p_;
    std::cv_status cs = std::cv_status::timeout;
    try { cs = s.rl.wait(std::chrono::milliseconds(5000)); } catch (const std::exception& e) { std::fprintf(stderr, "inkling2 lmh8: window: %s\n", e.what()); }
    if (cs != std::cv_status::no_timeout) {
        if (const char* f = std::getenv("INKLING2_SUSPECT_FILE")) if (FILE* fp = std::fopen(f, "w")) { std::fprintf(fp, "inkling2 lmh8 window did not complete\n"); std::fclose(fp); }
        std::fprintf(stderr, "inkling2 lmh8: WINDOW DID NOT COMPLETE: holding the context 90 s\n");
        std::this_thread::sleep_for(std::chrono::seconds(90));
        throw std::runtime_error("inkling2 lmh8: window did not complete");
    }
    s.y.sync_from_device();
    const auto t2 = std::chrono::steady_clock::now();
    t_dev += std::chrono::duration<double>(t2 - s.t0).count();
    const uint16_t* y = s.y.data();
    const int T = s.T;
    const float* cap = s.cap.data();
    inkling2_pool::for_static(VOCAB, [&](int64_t rw) {
        const int row = (int)rw;
        const int r = row / M_PER_ROUND, col = (row % M_PER_ROUND) / 128, core = (row % 128) / 32, rt = (row % 32) / 8, ri = row % 8;
        const uint16_t* yp = y + (size_t)r * 8192 + col * 1024 + core * 256 + rt * 64 + ri;
        for (int t = 0; t < T; t++) logits[(size_t)t * ld + row] = cap[yp[t * 8]];
    });
    t_dec += std::chrono::duration<double>(std::chrono::steady_clock::now() - t2).count();
    n++;
}
#endif
