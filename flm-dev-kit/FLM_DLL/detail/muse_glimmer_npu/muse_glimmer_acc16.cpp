// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file muse_glimmer_acc16.cpp
/// \brief The prefill matmuls on mm_acc16.xclbin, see muse_glimmer_acc16.hpp
#include <chrono>
#include <iostream>
#include <stdexcept>
#include "muse_glimmer_acc16.hpp"
#include "muse_glimmer_prefill_ops.hpp"

namespace {
using clk = std::chrono::steady_clock;
double us_since(clk::time_point& t) {
    const clk::time_point now = clk::now();
    const double us = std::chrono::duration<double, std::micro>(now - t).count();
    t = now;
    return us;
}

/// \brief the first nbytes of b to / from the device as up to 8 ranged syncs side by side (one sync is one cache
///        flush / invalidate loop on one core; a layer moves ~160 MB)
void par_sync(bytes& b, size_t nbytes, bool to_device) {
    constexpr size_t PIECE = 4u << 20, PAGE = 4096;
    const int n = (int)std::min<size_t>(8, (nbytes + PIECE - 1) / PIECE);
    if (n <= 1) {
        if (to_device) b.sync_to_device_bytes(nbytes);
        else b.sync_from_device_bytes(nbytes);
        return;
    }
    const size_t step = (nbytes / n + PAGE - 1) / PAGE * PAGE;
    muse_cpu::prefill_pool().run(n, [&](int64_t i0, int64_t i1, int) {
        for (int64_t i = i0; i < i1; i++) {
            const size_t o = (size_t)i * step;
            if (o >= nbytes) continue;
            const size_t s = std::min(step, nbytes - o);
            if (to_device) b.sync_range_to_device_exact(o, s);
            else b.sync_range_from_device_exact(o, s);
        }
    });
    std::atomic_thread_fence(std::memory_order_seq_cst);
}
}  // namespace

muse_glimmer_acc16::muse_glimmer_acc16(npu_xclbin_manager* npu, const std::string& xclbin, const muse_glimmer_desc& desc)
    : desc(desc) {
    mgr = npu->register_xclbin(xclbin);
    buf_owner = mgr->create_app();
    const uint32_t D = desc.D, DQ = desc.DQ, F = desc.ffn_width;
    if (!muse_acc16::supports(muse_acc16::ROUND_M, D, desc.kvqg_stride(), 0) || !muse_acc16::supports(muse_acc16::ROUND_M, DQ, D, 0)
        || !muse_acc16::supports(muse_acc16::ROUND_M, D, 2 * F, 5) || !muse_acc16::supports(muse_acc16::ROUND_M, F, D, 0)
        || (F / muse_acc16::K_SLICE) % 2 || F / muse_acc16::K_SLICE / 2 > muse_acc16::MAX_ITER
        || D / muse_acc16::K_SLICE > muse_acc16::MAX_ITER) {
        throw std::runtime_error("muse_glimmer_acc16: shapes the unit does not take");
    }
}

void muse_glimmer_acc16::prepare(int L_, int pos0) {
    L = L_;
    off = pos0 % (int)muse_acc16::ROUND_M;
    R = rows(off + L);
    const uint32_t D = desc.D, DQ = desc.DQ, F = desc.ffn_width;
    if (R > capacity) {
        // the x operands' padding rows stay zero (finite) from here on; the host only writes rows < L
        xd = buf_owner.create_bo_buffer<u8>(muse_acc16::x_bytes(R, D));
        xq = buf_owner.create_bo_buffer<u8>(muse_acc16::x_bytes(R, DQ));
        hid = buf_owner.create_bo_buffer<u8>(muse_acc16::hid_bytes(R, F));
        ykvqg = buf_owner.create_bo_buffer<bf16>((size_t)R * desc.kvqg_stride());
        yd0 = buf_owner.create_bo_buffer<bf16>((size_t)R * D);
        yd1 = buf_owner.create_bo_buffer<bf16>((size_t)R * D);
        memset(xd.data(), 0, xd.size());
        memset(xq.data(), 0, xq.size());
        memset(hid.data(), 0, hid.size());
        // write every zero-filled line back now: the host never writes hid or the y buffers again, and a dirty
        // line evicted later would land on rows the array wrote
        for (bytes* b : {(bytes*)&xd, (bytes*)&xq, (bytes*)&hid, (bytes*)&ykvqg, (bytes*)&yd0, (bytes*)&yd1}) b->sync_to_device();
        capacity = R;
    }
    std::unique_ptr<runs>& r = by_rows[R];
    if (!r) {
        r = std::make_unique<runs>();
        r->kvqg = mgr->create_app();
        r->o = mgr->create_app();
        r->glu = mgr->create_app();
        r->down0 = mgr->create_app();
        r->down1 = mgr->create_app();
        const muse_glimmer_layer_def& W = desc.layer;
        const uint32_t half = F / muse_acc16::K_SLICE / 2;
        muse_acc16::gen_mm(r->kvqg.seq(), R, D, desc.kvqg_stride(), 0, 0, W.attn_k.offset, 0);
        muse_acc16::gen_mm(r->o.seq(), R, DQ, D, 0, 0, W.attn_output.offset, 0);
        muse_acc16::gen_mm(r->glu.seq(), R, D, 2 * F, 0, 0, W.ffn_up.offset, 5, muse_glimmer_desc::UP_GATE_SLAB);
        muse_acc16::gen_mm(r->down0.seq(), R, F, D, 0, 0, W.ffn_down.offset, 0, 0, true, 0, half);
        muse_acc16::gen_mm(r->down1.seq(), R, F, D, 0, 0, W.ffn_down.offset, 0, 0, true, half, half);
    }
    cur = r.get();
}

void muse_glimmer_acc16::_run(const char* what, npu_app& app, buffer<bf16>* y, buffer<u8>* yh, buffer<u8>& x, buffer<u8>& w) {
    auto run = [&]() { return y ? app.run_for_state(*y, x, w) : app.run_for_state(*yh, x, w); };
    ert_cmd_state st = run();
    if (st != ERT_CMD_STATE_COMPLETED) {
        // the driver ended it and reset the array; every run reads its inputs and writes only its output
        std::cerr << "[muse] acc16 run " << what << " ended with state " << (int)st << ", running it again" << std::endl;
        st = run();
        if (st != ERT_CMD_STATE_COMPLETED)
            throw std::runtime_error(std::string("muse_glimmer_acc16: run ") + what + " failed twice (state "
                                     + std::to_string((int)st) + ")");
    }
    calls++;
}

void muse_glimmer_acc16::run_kvqg(buffer<u8>& proj) {
    clk::time_point t = clk::now();
    par_sync(xd, muse_acc16::x_bytes(R, desc.D), true);
    sync_us += us_since(t);
    _run("k|v|q|gate", cur->kvqg, &ykvqg, nullptr, xd, proj);
    run_us += us_since(t);
    par_sync(ykvqg, (size_t)(off + L) * desc.kvqg_stride() * sizeof(bf16), false);
    sync_us += us_since(t);
}

void muse_glimmer_acc16::run_o(buffer<u8>& proj) {
    clk::time_point t = clk::now();
    par_sync(xq, muse_acc16::x_bytes(R, desc.DQ), true);
    sync_us += us_since(t);
    _run("o", cur->o, &yd0, nullptr, xq, proj);
    run_us += us_since(t);
    par_sync(yd0, (size_t)(off + L) * desc.D * sizeof(bf16), false);
    sync_us += us_since(t);
}

void muse_glimmer_acc16::run_mlp(buffer<u8>& proj) {
    clk::time_point t = clk::now();
    par_sync(xd, muse_acc16::x_bytes(R, desc.D), true);
    sync_us += us_since(t);
    _run("up|gate", cur->glu, nullptr, &hid, xd, proj);
    _run("down 0", cur->down0, &yd0, nullptr, hid, proj);
    // down 1 runs while the host takes down 0's rows (yd0 is not one of its buffers)
    const size_t ybytes = (size_t)(off + L) * desc.D * sizeof(bf16);
    auto r1 = cur->down1.create_run(yd1, hid, proj);
    r1.start();
    clk::time_point t1 = clk::now();
    par_sync(yd0, ybytes, false);
    const double hidden = us_since(t1);
    const ert_cmd_state st = r1.wait();
    if (st != ERT_CMD_STATE_COMPLETED) {
        std::cerr << "[muse] acc16 run down 1 ended with state " << (int)st << ", running it again" << std::endl;
        _run("down 1", cur->down1, &yd1, nullptr, hid, proj);
    } else {
        calls++;
    }
    run_us += us_since(t) - hidden;
    sync_us += hidden;
    par_sync(yd1, ybytes, false);
    sync_us += us_since(t);
}
