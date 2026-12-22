// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file muse_glimmer_acc16.cpp
/// \brief The prefill matmuls on mm_acc16[s].xclbin and switched attention inside
///        mm_acc16s's hw context, see muse_glimmer_acc16.hpp
#include <algorithm>
#include <atomic>
#include <bit>
#include <cassert>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include "muse_glimmer_acc16.hpp"
#include "muse_glimmer_prefill_ops.hpp"
#include "npu_utils/runtime_wait.hpp"
#if !defined(FLM_USE_HRX)
#include "launch/txn/elf.hpp"
#endif

namespace {
const bool no_host_opt = std::getenv("MUSE_NO_HOST_OPT") != nullptr;
#if defined(FLM_USE_HRX)
constexpr bool is_hrx_backend = true;
#else
constexpr bool is_hrx_backend = false;
#endif
using clk = std::chrono::steady_clock;
double us_since(clk::time_point& t) {
    const clk::time_point now = clk::now();
    const double us = std::chrono::duration<double, std::micro>(now - t).count();
    t = now;
    return us;
}

/// \brief [offset, offset + nbytes) of b to / from the device (page-aligned, clamped to b.size()),
///        split across up to 16 parallel ranged syncs
void par_sync_range(bytes& b, size_t offset, size_t nbytes, bool to_device) {
    if (nbytes == 0 || offset >= b.size()) return;
    constexpr size_t PAGE = 4096;
    const size_t PIECE = no_host_opt ? (4u << 20) : (1u << 20);
    const size_t max_threads = no_host_opt ? 8 : 16;
    const size_t start = offset & ~(PAGE - 1);
    const size_t raw_end = std::min(b.size(), offset + nbytes);
    const size_t end = std::min(b.size(), (raw_end + PAGE - 1) & ~(PAGE - 1));
    const size_t len = end - start;
    if (len == 0) return;
    const int n = (int)std::min<size_t>(max_threads, (len + PIECE - 1) / PIECE);
    if (is_hrx_backend || n <= 1) {
        if (to_device) b.sync_range_to_device_exact(start, len);
        else b.sync_range_from_device_exact(start, len);
        std::atomic_thread_fence(std::memory_order_seq_cst);
        return;
    }
    const size_t step = (len / n + PAGE - 1) / PAGE * PAGE;
    muse_cpu::prefill_pool().run(n, [&](int64_t i0, int64_t i1, int) {
        for (int64_t i = i0; i < i1; i++) {
            const size_t o = start + (size_t)i * step;
            if (o >= end) continue;
            const size_t s = std::min(step, end - o);
            if (to_device) b.sync_range_to_device_exact(o, s);
            else b.sync_range_from_device_exact(o, s);
        }
    });
    std::atomic_thread_fence(std::memory_order_seq_cst);
}

#if !defined(FLM_USE_HRX)
// Switched-attention RTP and sequence contract (MuseGlimmer/prefill_overlay, overlay_aie.py attn)
constexpr uint32_t ATTN_RTP_ADDR = 64768;
constexpr uint32_t ATTN_OP_LOCK_REG = 0x1F000 + 16 * 15;
constexpr uint32_t ATTN_OP_ID = 2;   // OP_ATTN in prefill_overlay/kernel/dispatch.h
constexpr uint32_t ATTN_RTP_OP = 0, ATTN_RTP_CALLS = 1, ATTN_RTP_SWITCHED = 2;
constexpr uint32_t ATTN_RTP_L_BEGIN = 8, ATTN_RTP_L_CHUNKS = 9, ATTN_RTP_WINDOW = 10, ATTN_RTP_SINK = 12;
constexpr int ATTN_SINK_WORDS = 8;
constexpr int ATTN_ROWS = 4, ATTN_COLS = 8;

void write_attn_reg(npu_sequence* seq, int row, int col, uint32_t offset, uint32_t value) {
    seq->rtp_write(get_tile(row, col), offset, value);
}

/// \brief control sequence for switched attention inside mm_acc16s's hw context:
///        the mm_then_attn control packet already configured the array for attn and
///        restarted its DMA chains at ping, so RTP_SWITCHED = 1 is required
void gen_switched_attn_seq(npu_sequence* seq, uint32_t L_begin, uint32_t L_wanted, int MAX_L, int window, int DH,
                           int Heads, int KV_Heads, int heads_per_col) {
    constexpr float NO_SINK = -0x1.FEp127f;
    npu_tiles IT[4][2] = {{IT0, IT1}, {IT2, IT3}, {IT4, IT5}, {IT6, IT7}};
    const int lc = 16;
    const int num_cu = 4;
    const int heads_per_cu = 4;
    const int head_rounds = Heads / (num_cu * heads_per_cu);
    const int q_per_kv = Heads / KV_Heads;
    const int Q_chunks = L_wanted / (lc * 8);
    const size_t KV_CACHE_SIZE = (size_t)MAX_L * 2 * KV_Heads * DH;
    assert(L_wanted % (lc * 8) == 0 && Heads % (num_cu * heads_per_cu) == 0 && q_per_kv % (2 * heads_per_cu) == 0
           && head_rounds * heads_per_cu <= ATTN_SINK_WORDS);

    seq->clear_cmds();
    for (int r = 0; r < ATTN_ROWS; r++) {
        for (int c = 0; c < ATTN_COLS; c++) {
            for (int h = 0; h < head_rounds; h++)
                for (int k = 0; k < heads_per_cu; k++)
                    write_attn_reg(seq, r + 2, c, ATTN_RTP_ADDR + 4 * (ATTN_RTP_SINK + heads_per_cu * h + k),
                                   std::bit_cast<uint32_t>(NO_SINK));
            write_attn_reg(seq, r + 2, c, ATTN_RTP_ADDR + 4 * ATTN_RTP_L_BEGIN, L_begin);
            write_attn_reg(seq, r + 2, c, ATTN_RTP_ADDR + 4 * ATTN_RTP_L_CHUNKS, (uint32_t)Q_chunks);
            write_attn_reg(seq, r + 2, c, ATTN_RTP_ADDR + 4 * ATTN_RTP_WINDOW, (uint32_t)window);
            write_attn_reg(seq, r + 2, c, ATTN_RTP_ADDR + 4 * ATTN_RTP_OP, ATTN_OP_ID);
            write_attn_reg(seq, r + 2, c, ATTN_RTP_ADDR + 4 * ATTN_RTP_CALLS, (uint32_t)head_rounds);
            write_attn_reg(seq, r + 2, c, ATTN_RTP_ADDR + 4 * ATTN_RTP_SWITCHED, 1u);
        }
    }
    for (int r = 0; r < ATTN_ROWS; r++)
        for (int c = 0; c < ATTN_COLS; c++) write_attn_reg(seq, r + 2, c, ATTN_OP_LOCK_REG, 1u);

    const int data_per_round = lc * 8;
    for (int head = 0; head < head_rounds; head++) {
        for (int round = 0; round < Q_chunks; round++) {
            const int Lq_current = L_begin + round * data_per_round;
            const int kv_begin = std::max(Lq_current - window + 1, 0) / data_per_round * data_per_round;
            const int kv_length = (Lq_current + 2 * data_per_round - 1 - kv_begin) / data_per_round * data_per_round;
            const int bd_offset = (round % 2) * 8;
            for (int cu = 0; cu < num_cu; cu++) {
                const int head_offset = head * (num_cu * heads_per_cu) + cu * heads_per_cu;
                for (int col = 0; col < 2; col++) {
                    const size_t y_offset =
                        (size_t)head_offset * DH + (size_t)(round * data_per_round + col * lc * 4) * DH * Heads;
                    seq->npu_dma_memcpy_nd(2, 0, S2MM, IT[cu][col], (npu_bd_id)(bd_offset + 0), it_channel_0,
                                           {0, 0, 0, (uint32_t)y_offset},
                                           {1, (uint32_t)heads_per_cu, (uint32_t)4 * lc, (uint32_t)DH},
                                           {0, (uint32_t)DH, (uint32_t)DH * Heads, 1}, -1, 0, true, aggressive_cache);
                }
                const size_t q_offset = (size_t)head_offset * DH + (size_t)round * data_per_round * DH * Heads;
                seq->npu_dma_memcpy_nd(2, 1, MM2S, IT[cu][0], (npu_bd_id)(bd_offset + 1), it_channel_0,
                                       {0, 0, 0, (uint32_t)q_offset},
                                       {1, (uint32_t)heads_per_cu, (uint32_t)lc * 4, (uint32_t)DH},
                                       {0, (uint32_t)DH, (uint32_t)DH * Heads, 1}, -1, 0, false, aggressive_cache);
                seq->npu_dma_memcpy_nd(2, 1, MM2S, IT[cu][0], (npu_bd_id)(bd_offset + 2), it_channel_1,
                                       {0, 0, 0, (uint32_t)(q_offset + (size_t)lc * 4 * DH * Heads)},
                                       {1, (uint32_t)heads_per_cu, (uint32_t)lc * 4, (uint32_t)DH},
                                       {0, (uint32_t)DH, (uint32_t)DH * Heads, 1}, -1, 0, false, aggressive_cache);
            }
            const uint32_t row_stride = (uint32_t)(DH * heads_per_col);
            const uint32_t nb = (uint32_t)kv_length / 128;
            const uint32_t g = (nb + 1023) / 1024;
            const uint32_t rest = nb % g;
            assert(nb > 0 && 128 * g <= 1024);
            const std::vector<uint32_t> kv_size = {1, nb / g, 128 * g, (uint32_t)DH};
            const std::vector<uint32_t> kv_stride = {0, 128 * g * row_stride, row_stride, 1};
            const std::vector<uint32_t> rest_size = {1, 1, 128 * rest, (uint32_t)DH};
            const std::vector<uint32_t> rest_stride = {0, 0, row_stride, 1};
            const size_t rest_offset = (size_t)(nb - rest) * 128 * row_stride;
            for (int half = 0; half < num_cu / 2; half++) {
                const int kv_head = (head * (num_cu * heads_per_cu) + 2 * half * heads_per_cu) / q_per_kv;
                const size_t k_offset = (size_t)(kv_head / heads_per_col) * MAX_L * DH * heads_per_col
                                        + (size_t)(kv_head % heads_per_col) * DH + (size_t)kv_begin * DH * heads_per_col;
                const size_t v_offset = k_offset + KV_CACHE_SIZE / 2;
                seq->npu_dma_memcpy_nd(2, 2, MM2S, IT[2 * half + 1][1], (npu_bd_id)(bd_offset + 3), it_channel_0,
                                       {0, 0, 0, (uint32_t)k_offset}, kv_size, kv_stride, -1, 0, false,
                                       aggressive_cache);
                if (rest)
                    seq->npu_dma_memcpy_nd(2, 2, MM2S, IT[2 * half + 1][1], (npu_bd_id)(bd_offset + 5), it_channel_0,
                                           {0, 0, 0, (uint32_t)(k_offset + rest_offset)}, rest_size, rest_stride, -1, 0,
                                           false, aggressive_cache);
                seq->npu_dma_memcpy_nd(2, 2, MM2S, IT[2 * half + 1][1], (npu_bd_id)(bd_offset + 4), it_channel_1,
                                       {0, 0, 0, (uint32_t)v_offset}, kv_size, kv_stride, -1, 0, false,
                                       aggressive_cache);
                if (rest)
                    seq->npu_dma_memcpy_nd(2, 2, MM2S, IT[2 * half + 1][1], (npu_bd_id)(bd_offset + 6), it_channel_1,
                                           {0, 0, 0, (uint32_t)(v_offset + rest_offset)}, rest_size, rest_stride, -1, 0,
                                           false, aggressive_cache);
            }
            if (round > 0) {
                for (int cu = 0; cu < num_cu; cu++)
                    for (int col = 0; col < 2; col++) seq->npu_dma_wait(IT[cu][col], S2MM, it_channel_0);
            }
        }
        for (int cu = 0; cu < num_cu; cu++)
            for (int col = 0; col < 2; col++) seq->npu_dma_wait(IT[cu][col], S2MM, it_channel_0);
    }
    seq->cmds2seq();
}

void release_failed_runlist(std::unique_ptr<xrt::runlist>& rl) {
    if (!rl) return;
    try {
        const auto st = flm::npu::to_ert_cmd_state(rl->state());
        if (st == flm::npu::ErtCmdState::New || st == flm::npu::ErtCmdState::Queued
            || st == flm::npu::ErtCmdState::Running || st == flm::npu::ErtCmdState::Submitted) {
            (void)rl.release();
        }
    } catch (...) {
        (void)rl.release();
    }
    rl.reset();
}
#endif
}  // namespace

muse_glimmer_acc16::muse_glimmer_acc16(npu_xclbin_manager* npu, const std::string& xclbin,
                                       const muse_glimmer_desc& desc, bool share_, const std::string& xclbin_dir)
    : desc(desc), share(share_), split_down(std::getenv("MUSE_ACC16_SPLIT_DOWN") != nullptr) {
    mgr = npu->register_xclbin(xclbin);
    buf_owner = mgr->create_app();
    const uint32_t D = desc.D, DQ = desc.DQ, F = desc.ffn_width;
    if (!muse_acc16::supports(muse_acc16::ROUND_M, D, desc.kvqg_stride(), 0) || !muse_acc16::supports(muse_acc16::ROUND_M, DQ, D, 0)
        || !muse_acc16::supports(muse_acc16::ROUND_M, D, 2 * F, 5) || !muse_acc16::supports(muse_acc16::ROUND_M, F, D, 0)
        || F / muse_acc16::K_SLICE > 2 * muse_acc16::MAX_ITER || (split_down && (F / muse_acc16::K_SLICE) % 2)
        || D / muse_acc16::K_SLICE > muse_acc16::MAX_ITER) {
        throw std::runtime_error("muse_glimmer_acc16: shapes the unit does not take");
    }
#if !defined(FLM_USE_HRX)
    if (share && !npu->is_preemption_enabled()) {
        const std::string sw_file =
            xclbin_dir.empty() ? std::string() : (std::filesystem::path(xclbin_dir) / "muse_prefill.switches").string();
        if (ll.ensure(mgr, sw_file)) {
            switched_attn = true;
            attn_q = buf_owner.create_bo_buffer<bf16>((size_t)ATTN_MAX_ROWS * DQ);
            attn_o = buf_owner.create_bo_buffer<bf16>((size_t)ATTN_MAX_ROWS * DQ);
            std::memset(attn_q.data(), 0, attn_q.size());
            std::memset(attn_o.data(), 0, attn_o.size());
            attn_q.sync_to_device();
            attn_o.sync_to_device();
            auto elf_writer = [](const uint32_t* w, size_t n) {
                return launch::txn::to_elf(std::vector<uint32_t>(w, w + n));
            };
            attn_swa = mgr->create_app();
            attn_swa.set_elf_writer(elf_writer);
            attn_full = mgr->create_app();
            attn_full.set_elf_writer(elf_writer);
            attn_rls.resize(desc.num_hidden_layers);
        }
    }
#else
    (void)xclbin_dir;
#endif
}

void muse_glimmer_acc16::prepare(int L_, int pos0) {
    L = L_;
    off = pos0 % (int)muse_acc16::ROUND_M;
    R = rows(off + L);
    const uint32_t D = desc.D, DQ = desc.DQ, F = desc.ffn_width;
    if (R > capacity) {
        // the x operands' padding rows stay zero (finite) from here on; the host only writes rows [off, off + L)
        xd = buf_owner.create_bo_buffer<u8>(muse_acc16::x_bytes(R, D));
        xq = buf_owner.create_bo_buffer<u8>(muse_acc16::x_bytes(R, DQ));
        hid = buf_owner.create_bo_buffer<u8>(muse_acc16::hid_bytes(R, F, share));
        ykvqg = buf_owner.create_bo_buffer<bf16>((size_t)R * desc.kvqg_stride());
        yd0 = buf_owner.create_bo_buffer<bf16>((size_t)R * D);
        if (split_down) yd1 = buf_owner.create_bo_buffer<bf16>((size_t)R * D);
        memset(xd.data(), 0, xd.size());
        memset(xq.data(), 0, xq.size());
        memset(hid.data(), 0, hid.size());
        // write every zero-filled line back now: the host never writes hid or the y buffers again, and a dirty
        // line evicted later would land on rows the array wrote
        for (bytes* b : {(bytes*)&xd, (bytes*)&xq, (bytes*)&hid, (bytes*)&ykvqg, (bytes*)&yd0}) b->sync_to_device();
        if (split_down) yd1.sync_to_device();
        capacity = R;
    }
    std::unique_ptr<runs>& r = by_rows[R];
    if (!r) {
        r = std::make_unique<runs>();
        r->kvqg = mgr->create_app();
        r->o = mgr->create_app();
        r->glu = mgr->create_app();
        r->down0 = mgr->create_app();
        const muse_glimmer_layer_def& W = desc.layer;
        muse_acc16::gen_mm(r->kvqg.seq(), R, D, desc.kvqg_stride(), 0, 0, W.attn_k.offset, 0, 0, false, 0, 0, share);
        muse_acc16::gen_mm(r->o.seq(), R, DQ, D, 0, 0, W.attn_output.offset, 0, 0, false, 0, 0, share);
        muse_acc16::gen_mm(r->glu.seq(), R, D, 2 * F, 0, 0, W.ffn_up.offset, 5, muse_glimmer_desc::UP_GATE_SLAB, false,
                           0, 0, share);
        if (split_down) {
            r->down1 = mgr->create_app();
            const uint32_t half = F / muse_acc16::K_SLICE / 2;
            muse_acc16::gen_mm(r->down0.seq(), R, F, D, 0, 0, W.ffn_down.offset, 0, 0, true, 0, half, share);
            muse_acc16::gen_mm(r->down1.seq(), R, F, D, 0, 0, W.ffn_down.offset, 0, 0, true, half, half, share);
        } else {
            muse_acc16::gen_mm(r->down0.seq(), R, F, D, 0, 0, W.ffn_down.offset, 0, 0, true, 0, 0, share);
            const uint32_t n_chunks = (uint32_t)R / muse_acc16::ROUND_M;
            if (n_chunks >= 2) {
                const uint32_t kd0 = n_chunks - 1, kd1 = 1;
                const uint32_t og0 = n_chunks / 2, og1 = n_chunks - og0;
                for (int p = 0; p < 2; p++) {
                    r->kvqg_p[p] = mgr->create_app();
                    r->o_p[p] = mgr->create_app();
                    r->glu_p[p] = mgr->create_app();
                    r->down0_p[p] = mgr->create_app();
                }
                muse_acc16::gen_mm(r->kvqg_p[0].seq(), kd0 * muse_acc16::ROUND_M, D, desc.kvqg_stride(), 0, 0,
                                   W.attn_k.offset, 0, 0, false, 0, 0, share, 0);
                muse_acc16::gen_mm(r->kvqg_p[1].seq(), kd1 * muse_acc16::ROUND_M, D, desc.kvqg_stride(), 0, 0,
                                   W.attn_k.offset, 0, 0, false, 0, 0, share, kd0);
                muse_acc16::gen_mm(r->o_p[0].seq(), og0 * muse_acc16::ROUND_M, DQ, D, 0, 0, W.attn_output.offset, 0, 0,
                                   false, 0, 0, share, 0);
                muse_acc16::gen_mm(r->o_p[1].seq(), og1 * muse_acc16::ROUND_M, DQ, D, 0, 0, W.attn_output.offset, 0, 0,
                                   false, 0, 0, share, og0);
                muse_acc16::gen_mm(r->glu_p[0].seq(), og0 * muse_acc16::ROUND_M, D, 2 * F, 0, 0, W.ffn_up.offset, 5,
                                   muse_glimmer_desc::UP_GATE_SLAB, false, 0, 0, share, 0, R);
                muse_acc16::gen_mm(r->glu_p[1].seq(), og1 * muse_acc16::ROUND_M, D, 2 * F, 0, 0, W.ffn_up.offset, 5,
                                   muse_glimmer_desc::UP_GATE_SLAB, false, 0, 0, share, og0, R);
                muse_acc16::gen_mm(r->down0_p[0].seq(), kd0 * muse_acc16::ROUND_M, F, D, 0, 0, W.ffn_down.offset, 0, 0,
                                   true, 0, 0, share, 0);
                muse_acc16::gen_mm(r->down0_p[1].seq(), kd1 * muse_acc16::ROUND_M, F, D, 0, 0, W.ffn_down.offset, 0, 0,
                                   true, 0, 0, share, kd0);
            }
        }
    }
    cur = r.get();
}

void muse_glimmer_acc16::prepare_attn(int L_, int pos0_, uint32_t MAX_L_) {
#if !defined(FLM_USE_HRX)
    assert(switched_attn);
    const int pad = (L_ + 127) / 128 * 128;
    assert(pad <= ATTN_MAX_ROWS && pos0_ + L_ <= (int)MAX_L_);
    const int kv_end = (pos0_ + pad + 127) / 128 * 128;
    assert(kv_end <= (int)(MAX_L_ + muse_glimmer_desc::KV_TAIL_ROWS));
    // q rows past L (padding) only have to be finite; flush them once so per-layer fused syncs only touch [0, L)
    std::fill(attn_q.data() + (size_t)L_ * desc.DQ, attn_q.data() + (size_t)pad * desc.DQ, (bf16)0.0f);
    if (pad > L_) {
        attn_q.sync_range_to_device_exact((size_t)L_ * desc.DQ * sizeof(bf16),
                                          (size_t)(pad - L_) * desc.DQ * sizeof(bf16));
    }
    if (L_ == attn_L && pos0_ == attn_pos0 && MAX_L_ == attn_MAX_L) return;
    attn_L = L_;
    attn_L_pad = pad;
    attn_pos0 = pos0_;
    attn_MAX_L = MAX_L_;
    for (auto& slot : attn_rls) {
        slot.rl.reset();
        slot.kv = nullptr;
    }
    const int heads_per_col = desc.num_kv_heads / muse_glimmer_desc::ATTN_COLS;
    gen_switched_attn_seq(attn_swa.seq(), (uint32_t)pos0_, (uint32_t)pad, (int)MAX_L_, (int)desc.sliding_window,
                          desc.DH, desc.num_heads, desc.num_kv_heads, heads_per_col);
    attn_swa.update_ctrl_seq();
    gen_switched_attn_seq(attn_full.seq(), (uint32_t)pos0_, (uint32_t)pad, (int)MAX_L_, (int)MAX_L_, desc.DH,
                          desc.num_heads, desc.num_kv_heads, heads_per_col);
    attn_full.update_ctrl_seq();
#else
    (void)L_;
    (void)pos0_;
    (void)MAX_L_;
#endif
}

void muse_glimmer_acc16::start_attn(buffer<bf16>& kv_cache, int layer, bool sliding, bool sync_q) {
#if !defined(FLM_USE_HRX)
    assert(switched_attn && layer >= 0 && layer < (int)attn_rls.size());
    if (sync_q) {
        const size_t DQ = desc.DQ;
        clk::time_point t = clk::now();
        par_sync_range(attn_q, 0, (size_t)attn_L_pad * DQ * sizeof(bf16), true);
        attn_sync_us += us_since(t);
    }

    auto& slot = attn_rls[layer];
    npu_app& app = sliding ? attn_swa : attn_full;
    if (!slot.rl || slot.kv != kv_cache.data()) {
        std::vector<muse_vision_launch::hop> hops;
        hops.push_back({"mm_then_attn", {app.create_run(attn_o, attn_q, kv_cache)}});
        slot.rl = std::make_unique<xrt::runlist>(ll.build(mgr, hops, "attn_then_mm"));
        slot.kv = kv_cache.data();
    }
    attn_start_failed = false;
    attn_t0_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(clk::now().time_since_epoch()).count();
    try {
        slot.rl->execute();
    } catch (const std::exception& e) {
        std::cerr << "[muse] switched attention layer " << layer << " start failed (" << e.what()
                  << "), will retry" << std::endl;
        release_failed_runlist(slot.rl);
        slot.kv = nullptr;
        attn_start_failed = true;
    }
#else
    (void)kv_cache;
    (void)layer;
    (void)sliding;
    (void)sync_q;
#endif
}

bool muse_glimmer_acc16::poll_attn(int layer) {
#if !defined(FLM_USE_HRX)
    if (!switched_attn || attn_start_failed || layer < 0 || layer >= (int)attn_rls.size()) return true;
    auto& slot = attn_rls[layer];
    if (!slot.rl) return true;
    try {
        return slot.rl->poll();
    } catch (...) {
        return true;
    }
#else
    (void)layer;
    return true;
#endif
}

bool muse_glimmer_acc16::finish_attn(buffer<bf16>& kv_cache, int layer, bool sliding, bool sync_o) {
#if !defined(FLM_USE_HRX)
    assert(switched_attn && layer >= 0 && layer < (int)attn_rls.size());
    const size_t DQ = desc.DQ;
    auto& slot = attn_rls[layer];
    npu_app& app = sliding ? attn_swa : attn_full;
    bool retried = false;
    auto rebuild_and_exec = [&]() {
        retried = true;
        std::vector<muse_vision_launch::hop> hops;
        hops.push_back({"mm_then_attn", {app.create_run(attn_o, attn_q, kv_cache)}});
        slot.rl = std::make_unique<xrt::runlist>(ll.build(mgr, hops, "attn_then_mm"));
        slot.kv = kv_cache.data();
        slot.rl->execute();
        flm::npu::wait_for_completion(*slot.rl, "muse switched attention");
    };
    if (attn_start_failed) {
        try {
            rebuild_and_exec();
        } catch (...) {
            release_failed_runlist(slot.rl);
            slot.kv = nullptr;
            throw;
        }
    } else {
        try {
            flm::npu::wait_for_completion(*slot.rl, "muse switched attention");
        } catch (const std::exception& e) {
            std::cerr << "[muse] switched attention layer " << layer << " failed (" << e.what()
                      << "), running it again" << std::endl;
            release_failed_runlist(slot.rl);
            slot.kv = nullptr;
            try {
                rebuild_and_exec();
            } catch (...) {
                release_failed_runlist(slot.rl);
                slot.kv = nullptr;
                throw;
            }
        }
    }
    clk::time_point t = clk::now();
    const int64_t now_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(t.time_since_epoch()).count();
    attn_us += (double)(now_ns - attn_t0_ns) / 1000.0;
    attn_calls++;
    if (sync_o) {
        const size_t o_rows = no_host_opt ? (size_t)attn_L_pad : (size_t)attn_L;
        par_sync_range(attn_o, 0, o_rows * DQ * sizeof(bf16), false);
        attn_sync_us += us_since(t);
    }
    return retried;
#else
    (void)kv_cache;
    (void)layer;
    (void)sliding;
    (void)sync_o;
    return false;
#endif
}

void muse_glimmer_acc16::run_attn(buffer<bf16>& kv_cache, int layer, bool sliding) {
    start_attn(kv_cache, layer, sliding);
    finish_attn(kv_cache, layer, sliding);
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

void muse_glimmer_acc16::run_kvqg(buffer<u8>& proj, bool sync_x, bool sync_y) {
    clk::time_point t = clk::now();
    if (sync_x) {
        if (no_host_opt) {
            par_sync_range(xd, 0, muse_acc16::x_bytes(R, desc.D), true);
        } else {
            const size_t g0 = (size_t)(off / 8), g1 = (size_t)((off + L + 7) / 8);
            const size_t gb = muse_acc16::x_bytes(8, desc.D);
            par_sync_range(xd, g0 * gb, (g1 - g0) * gb, true);
        }
        sync_us += us_since(t);
    }
    _run("k|v|q|gate", cur->kvqg, &ykvqg, nullptr, xd, proj);
    const double dt = us_since(t);
    run_us += dt;
    op_us[0] += dt;
    if (sync_y) {
        if (no_host_opt) {
            par_sync_range(ykvqg, 0, (size_t)(off + L) * desc.kvqg_stride() * sizeof(bf16), false);
        } else {
            par_sync_range(ykvqg, (size_t)off * desc.kvqg_stride() * sizeof(bf16),
                           (size_t)L * desc.kvqg_stride() * sizeof(bf16), false);
        }
        sync_us += us_since(t);
    }
}

void muse_glimmer_acc16::run_o(buffer<u8>& proj, bool sync_x, bool sync_y) {
    clk::time_point t = clk::now();
    if (sync_x) {
        if (no_host_opt) {
            par_sync_range(xq, 0, muse_acc16::x_bytes(R, desc.DQ), true);
        } else {
            const size_t g0 = (size_t)(off / 8), g1 = (size_t)((off + L + 7) / 8);
            const size_t gb = muse_acc16::x_bytes(8, desc.DQ);
            par_sync_range(xq, g0 * gb, (g1 - g0) * gb, true);
        }
        sync_us += us_since(t);
    }
    _run("o", cur->o, &yd0, nullptr, xq, proj);
    const double dt = us_since(t);
    run_us += dt;
    op_us[1] += dt;
    if (sync_y) {
        if (no_host_opt) {
            par_sync_range(yd0, 0, (size_t)(off + L) * desc.D * sizeof(bf16), false);
        } else {
            par_sync_range(yd0, (size_t)off * desc.D * sizeof(bf16), (size_t)L * desc.D * sizeof(bf16), false);
        }
        sync_us += us_since(t);
    }
}

void muse_glimmer_acc16::run_mlp(buffer<u8>& proj, bool sync_x, bool sync_y) {
    clk::time_point t = clk::now();
    if (sync_x) {
        if (no_host_opt) {
            par_sync_range(xd, 0, muse_acc16::x_bytes(R, desc.D), true);
        } else {
            const size_t g0 = (size_t)(off / 8), g1 = (size_t)((off + L + 7) / 8);
            const size_t gb = muse_acc16::x_bytes(8, desc.D);
            par_sync_range(xd, g0 * gb, (g1 - g0) * gb, true);
        }
        sync_us += us_since(t);
    }
    _run("up|gate", cur->glu, nullptr, &hid, xd, proj);
    const double dt_glu = us_since(t);
    run_us += dt_glu;
    op_us[2] += dt_glu;
    _run("down 0", cur->down0, &yd0, nullptr, hid, proj);
    const double dt_d0 = us_since(t);
    run_us += dt_d0;
    op_us[3] += dt_d0;
    const size_t yoff = no_host_opt ? 0 : (size_t)off * desc.D * sizeof(bf16);
    const size_t ybytes = (no_host_opt ? (size_t)(off + L) : (size_t)L) * desc.D * sizeof(bf16);
    if (!split_down) {
        if (sync_y) {
            par_sync_range(yd0, yoff, ybytes, false);
            sync_us += us_since(t);
        }
        return;
    }
    // down 1 runs while the host takes down 0's rows (yd0 is not one of its buffers)
    auto r1 = cur->down1.create_run(yd1, hid, proj);
    r1.start();
    clk::time_point t1 = clk::now();
    par_sync_range(yd0, yoff, ybytes, false);
    const double hidden = us_since(t1);
    const ert_cmd_state st = r1.wait();
    if (st != ERT_CMD_STATE_COMPLETED) {
        flm::npu::release_failed_run(r1);
        std::cerr << "[muse] acc16 run down 1 ended with state " << (int)st << ", running it again" << std::endl;
        _run("down 1", cur->down1, &yd1, nullptr, hid, proj);
    } else {
        calls++;
    }
    const double dt_d1 = us_since(t) - hidden;
    run_us += dt_d1;
    op_us[4] += dt_d1 + hidden;
    sync_us += hidden;
    par_sync_range(yd1, yoff, ybytes, false);
    sync_us += us_since(t);
}

bool muse_glimmer_acc16::_wait_chunk(const char* what, int op_idx, npu_app& app, run_handle& run, buffer<bf16>* y,
                                     buffer<u8>* yh, buffer<u8>& x, buffer<u8>& w) {
    clk::time_point t = clk::now();
    const ert_cmd_state st = run.wait();
    bool retried = false;
    if (st != ERT_CMD_STATE_COMPLETED) {
        flm::npu::release_failed_run(run);
        std::cerr << "[muse] acc16 run " << what << " ended with state " << (int)st << ", running it again" << std::endl;
        _run(what, app, y, yh, x, w);
        retried = true;
    } else {
        calls++;
    }
    const double dt = us_since(t);
    run_us += dt;
    op_us[op_idx] += dt;
    return retried;
}

muse_glimmer_acc16::run_handle muse_glimmer_acc16::start_kvqg_part(int part, buffer<u8>& proj) {
    auto r = cur->kvqg_p[part].create_run(ykvqg, xd, proj);
    r.start();
    return r;
}

bool muse_glimmer_acc16::wait_kvqg_part(int part, run_handle& run, buffer<u8>& proj) {
    return _wait_chunk(part == 0 ? "k|v|q|gate head" : "k|v|q|gate tail", 0, cur->kvqg_p[part], run, &ykvqg, nullptr,
                       xd, proj);
}

muse_glimmer_acc16::run_handle muse_glimmer_acc16::start_o_part(int part, buffer<u8>& proj) {
    auto r = cur->o_p[part].create_run(yd0, xq, proj);
    r.start();
    return r;
}

bool muse_glimmer_acc16::wait_o_part(int part, run_handle& run, buffer<u8>& proj) {
    return _wait_chunk(part == 0 ? "o head" : "o tail", 1, cur->o_p[part], run, &yd0, nullptr, xq, proj);
}

muse_glimmer_acc16::run_handle muse_glimmer_acc16::start_glu_part(int part, buffer<u8>& proj) {
    auto r = cur->glu_p[part].create_run(hid, xd, proj);
    r.start();
    return r;
}

bool muse_glimmer_acc16::wait_glu_part(int part, run_handle& run, buffer<u8>& proj) {
    return _wait_chunk(part == 0 ? "up|gate head" : "up|gate tail", 2, cur->glu_p[part], run, nullptr, &hid, xd, proj);
}

muse_glimmer_acc16::run_handle muse_glimmer_acc16::start_down0_part(int part, buffer<u8>& proj) {
    auto r = cur->down0_p[part].create_run(yd0, hid, proj);
    r.start();
    return r;
}

bool muse_glimmer_acc16::wait_down0_part(int part, run_handle& run, buffer<u8>& proj) {
    return _wait_chunk(part == 0 ? "down 0 head" : "down 0 tail", 3, cur->down0_p[part], run, &yd0, nullptr, hid, proj);
}
