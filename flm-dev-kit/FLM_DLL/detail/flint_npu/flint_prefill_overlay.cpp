// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file flint_prefill_overlay.cpp
/// \brief The prefill overlay: switching the array between its ops, and the ops' runs
/// \note gen_switch / gen_dispatch / gen_attn_seq / rtm_rearm / glu_gather_dma are the
///       ones the overlay's own test checks bit for bit against the standalone xclbins
///       (FLM_Xclbin/Flint/prefill_overlay/host/overlay_host.hpp).
#include <algorithm>
#include <atomic>
#include <bit>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <numeric>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>
#include "flint_prefill_overlay.hpp"
#include "flint_prefill_ops.hpp"
#if !defined(FLM_USE_HRX)
#include "launch/txn/elf.hpp"
#endif

// Each op's configuration (routes, BDs, lock values, chain starts), generated from
// the overlay build by FLM_Xclbin/Flint/prefill_overlay/tools/extract_txn2.py
// (its host/op_configs.hpp). Copy it again whenever the overlay is rebuilt.
namespace flint_overlay_cfg {
#include "flint_overlay_configs.hpp"
}

namespace {
using namespace flint_overlay_cfg;

// must match the overlay's iron/layout.py
constexpr uint32_t RTP_ADDR = 64768;                   // every core's RTP block
constexpr int RTP_OP = 0, RTP_CALLS = 1, RTP_SWITCHED = 2;
// K_div_k[0] = Din / 512, K_div_k[1] = rows per core row / 16: two consecutive words
constexpr int RTP_DQ_K_DIV_K = 4, RTP_DQ_M = 5, RTP_DQ_ACT = 6;
constexpr uint32_t DQ_ACT_GLU = 3;                     // y = silu(gate) * up of the core's two n slices
constexpr int RTP_AT_L_BEGIN = 8, RTP_AT_L_CHUNKS = 9, RTP_AT_WINDOW = 10;
constexpr int RTP_AT_SINK = 12, AT_SINK_WORDS = 8;      // a core's sink per head round (fp32 bits)
constexpr uint32_t OP_LOCK_REG = 0x1F000 + 16 * 15;    // core lock 15 value register
constexpr uint32_t DMA_CTRL_RESET = 0x2;               // bit 1 of a DMA channel control register
constexpr int ROWS = 4, ATTN_COLS = 8, DQ_COLS = 8;
constexpr int ATTN_ROWS_PER_ROUND = 128;               // q rows of one attention round (lc 16 x 8)

/// \brief lap(acc): adds the time since the last lap (or reset) to acc
struct stopwatch {
    std::chrono::steady_clock::time_point t = std::chrono::steady_clock::now();
    void reset() { t = std::chrono::steady_clock::now(); }
    void lap(double& acc) { lap(acc, nullptr, nullptr); }
    /// \brief close an interval and, under FLINT_TRACE, put it on `track` as `what`
    void lap(double& acc, const char* track, const char* what) {
        const auto now = std::chrono::steady_clock::now();
        acc += std::chrono::duration<double, std::micro>(now - t).count();
        if (track) hrx::tracer().slice(track, what, t, now);
        t = now;
    }
};

void write_reg(npu_sequence* seq, uint32_t row, uint32_t col, uint32_t offset, uint32_t value) {
    seq->rtp_write(get_tile(row, col), offset, value);   // a plain register write
}

const op_config& config_of(int op) {
    return op == flint_prefill_overlay::OP_DQ ? op_dq : op_attn;
}

using reg_key = std::tuple<uint32_t, uint32_t, uint32_t>;

/// \brief (col, row, offset) of every register of one kind that either op writes
template <typename Get>
std::vector<reg_key> union_of(Get get) {
    std::set<reg_key> all;
    for (const op_config* cfg : {&op_dq, &op_attn})
        for (const reg_write& w : get(*cfg)) all.insert({w.col, w.row, w.offset});
    return {all.begin(), all.end()};
}

/// \brief the value `regs` gives (col, row, offset), 0 if it doesn't write it
uint32_t value_in(const std::vector<reg_write>& regs, const reg_key& key) {
    for (const reg_write& w : regs)
        if (w.col == std::get<0>(key) && w.row == std::get<1>(key) && w.offset == std::get<2>(key)) return w.value;
    return 0;
}

size_t write_bd(npu_sequence* seq, const reg_block& b) {
    for (size_t i = 0; i < b.words.size(); i++) write_reg(seq, b.row, b.col, b.offset + 4 * (uint32_t)i, b.words[i]);
    return b.words.size();
}

/// \brief configure the array for op `to`, coming from op `from` (OP_NONE: unknown,
///        so everything is written): stop the DMA channels, then write the op's
///        stream switches, BDs and lock values, then start its chains
void gen_switch(npu_sequence* seq, int to, int from) {
    static const std::vector<reg_key> sw_regs = union_of([](const op_config& c) -> const auto& { return c.sw; });
    static const std::vector<reg_key> lock_regs = union_of([](const op_config& c) -> const auto& { return c.locks; });
    const op_config& cfg = config_of(to);
    const bool full = from == flint_prefill_overlay::OP_NONE;

    // 1. reset the channels the old op runs on: its chains loop forever on a lock
    auto reset = [&](uint32_t row, uint32_t col, uint32_t offset) {
        seq->npu_maskwrite(get_tile(row, col), offset, DMA_CTRL_RESET, DMA_CTRL_RESET);
        seq->npu_maskwrite(get_tile(row, col), offset, 0, DMA_CTRL_RESET);
    };
    if (full) {
        for (const reg_write& ch : all_channels) reset(ch.row, ch.col, ch.offset);
    } else {
        for (const chain_start& s : config_of(from).starts) reset(s.row, s.col, s.ctrl_offset);
    }
    // 2. routes: the op's value, 0 (port off) where only the other op routes;
    //    after a known op only the registers whose value differs
    for (const reg_key& key : sw_regs) {
        const uint32_t v = value_in(cfg.sw, key);
        if (!full && v == value_in(config_of(from).sw, key)) continue;
        write_reg(seq, std::get<1>(key), std::get<0>(key), std::get<2>(key), v);
    }
    for (const mask_write& m : cfg.mux) seq->npu_maskwrite(get_tile(m.row, m.col), m.offset, m.value, m.mask);
    // 3. BDs only one op uses stay loaded once written (full switch); the few
    //    both ops use are this op's again after every switch
    if (full) {
        for (const op_config* c : {&op_dq, &op_attn})
            for (const reg_block& b : c->bds)
                if (!b.shared) write_bd(seq, b);
    }
    for (const reg_block& b : cfg.bds)
        if (b.shared) write_bd(seq, b);
    // 4. lock values, after the reset (a reset chain may hold a lock count);
    //    not the op lock: every core is waiting on it
    for (const reg_key& key : lock_regs) {
        if (std::get<1>(key) >= 2 && std::get<2>(key) == OP_LOCK_REG) continue;
        write_reg(seq, std::get<1>(key), std::get<0>(key), std::get<2>(key), value_in(cfg.locks, key));
    }
    // 5. start the op's chains
    for (const chain_start& s : cfg.starts) {
        write_reg(seq, s.row, s.col, s.queue_offset, s.queue_value);
        write_reg(seq, s.row, s.col, s.ctrl_offset, s.ctrl_value);
    }
}

/// \brief each core's RTP block for one run of `op`, then let the cores go
void gen_dispatch(npu_sequence* seq, int op, int calls, bool switched, int cols,
                  std::initializer_list<std::pair<int, uint32_t>> extra) {
    for (int r = 0; r < ROWS; r++) {
        for (int c = 0; c < cols; c++) {
            for (const auto& [idx, value] : extra) write_reg(seq, r + 2, c, RTP_ADDR + 4 * idx, value);
            write_reg(seq, r + 2, c, RTP_ADDR + 4 * RTP_OP, op);
            write_reg(seq, r + 2, c, RTP_ADDR + 4 * RTP_CALLS, calls);
            write_reg(seq, r + 2, c, RTP_ADDR + 4 * RTP_SWITCHED, switched ? 1 : 0);
        }
    }
    // after all RTPs: a core reads its block as soon as its lock is set
    for (int r = 0; r < ROWS; r++)
        for (int c = 0; c < cols; c++) write_reg(seq, r + 2, c, OP_LOCK_REG, 1);
}

// ---- dequant_mm: runtime m (rows per core row) and the fused GLU -------------------
// The array works on blocks of 4 core rows x m rows, m a multiple of 16 up to the 128
// the design is built for. m lives in the cores' RTP (RTP_DQ_M, read once a call's
// first weights are in), the shim x / y descriptors and the memtile DMA lengths, which
// the switch loads for m = 128: a run with another m (or the GLU) re-arms the memtiles
// and puts them back at its end, so the switch's picture of the dq op stays true.
// The overlay's tools/check_memtile_bds.py checks the ids and values below.
constexpr uint32_t MT_BD_BASE = 0xA0000, MT_BD_STRIDE = 0x20, MT_LOCK_BASE = 0xC0000, MT_LOCK_STRIDE = 0x10;
struct rtm_channel { uint32_t ctrl; uint32_t start_bd; };
constexpr rtm_channel MT_X_CH[] = {{0xA0600, 0}, {0xA0630, 2}};                                                 // S2MM0, MM2S0
constexpr rtm_channel MT_Y_CH[] = {{0xA0608, 24}, {0xA0610, 6}, {0xA0618, 26}, {0xA0620, 8}, {0xA0638, 28}};   // S2MM1-4, MM2S1
constexpr uint32_t MT_X_S2MM[] = {0, 1};
constexpr uint32_t MT_X_MM2S[] = {2, 3, 4, 5};
constexpr uint32_t MT_Y_S2MM[] = {6, 7, 8, 9, 24, 25, 26, 27};
constexpr uint32_t MT_Y_MM2S[] = {28, 29};
constexpr uint32_t MT_X_LOCKS[] = {0, 1, 2, 3, 4}, MT_X_LOCK_INIT[] = {2, 0, 0, 0, 0};
constexpr uint32_t MT_Y_LOCKS[] = {5, 6, 7, 8},    MT_Y_LOCK_INIT[] = {4, 4, 0, 0};
// GLU: a core sends 32 columns per row instead of 64 (y S2MM D2 wrap 8 -> 4 tiles,
// y MM2S D0 wrap 32 -> 16 words, lengths halve)
enum rtm_y_mode : uint32_t { RTM_Y_PLAIN = 0, RTM_Y_GLU = 1, RTM_Y_RESTORE = 2 };
constexpr uint32_t MT_Y_S2MM_D2_PLAIN = (8u << 17) | 3u, MT_Y_S2MM_D2_GLU = (4u << 17) | 3u;   // word 4
constexpr uint32_t MT_Y_MM2S_D0_PLAIN = 32u << 17,       MT_Y_MM2S_D0_GLU = 16u << 17;          // word 2

/// \brief put the memtile x / y paths on m rows per core row (m = 128, RTM_Y_RESTORE:
///        back to what the switch loads). Reset the channels, put their locks back
///        (writing the maximum first grants an acquire still pending), rewrite the
///        lengths, start the chains again.
void rtm_rearm(npu_sequence* seq, uint32_t m, uint32_t ymode) {
    auto bd_word = [](uint32_t bd, uint32_t word) { return MT_BD_BASE + MT_BD_STRIDE * bd + 4 * word; };
    const bool glu = ymode == RTM_Y_GLU;
    for (uint32_t col = 0; col < (uint32_t)DQ_COLS; col++) {
        const npu_tiles mt = get_tile(1, col);
        const bool has_x = (col % 2) == 0;     // the x of core row r enters through memtile 2r
        if (has_x) for (auto& c : MT_X_CH) seq->rtp_write(mt, c.ctrl, DMA_CTRL_RESET);
        for (auto& c : MT_Y_CH) seq->rtp_write(mt, c.ctrl, DMA_CTRL_RESET);
        if (has_x)
            for (uint32_t i = 0; i < 5; i++) {
                seq->rtp_write(mt, MT_LOCK_BASE + MT_LOCK_STRIDE * MT_X_LOCKS[i], 63);
                seq->rtp_write(mt, MT_LOCK_BASE + MT_LOCK_STRIDE * MT_X_LOCKS[i], MT_X_LOCK_INIT[i]);
            }
        for (uint32_t i = 0; i < 4; i++) {
            seq->rtp_write(mt, MT_LOCK_BASE + MT_LOCK_STRIDE * MT_Y_LOCKS[i], 63);
            seq->rtp_write(mt, MT_LOCK_BASE + MT_LOCK_STRIDE * MT_Y_LOCKS[i], MT_Y_LOCK_INIT[i]);
        }
        if (has_x) {
            for (uint32_t bd : MT_X_S2MM) seq->rtp_write(mt, bd_word(bd, 0), m * 256);
            for (uint32_t bd : MT_X_MM2S) seq->rtp_write(mt, bd_word(bd, 0), m * 128);
        }
        for (uint32_t bd : MT_Y_S2MM) {
            seq->rtp_write(mt, bd_word(bd, 0), glu ? m * 16 : m * 32);
            if (ymode != RTM_Y_PLAIN) seq->rtp_write(mt, bd_word(bd, 4), glu ? MT_Y_S2MM_D2_GLU : MT_Y_S2MM_D2_PLAIN);
        }
        for (uint32_t bd : MT_Y_MM2S) {
            seq->rtp_write(mt, bd_word(bd, 0), glu ? m * 64 : m * 128);
            if (ymode != RTM_Y_PLAIN) seq->rtp_write(mt, bd_word(bd, 2), glu ? MT_Y_MM2S_D0_GLU : MT_Y_MM2S_D0_PLAIN);
            seq->rtp_write(mt, bd_word(bd, 4), (m << 17) | 0x1F);
        }
        if (has_x) for (auto& c : MT_X_CH) { seq->rtp_write(mt, c.ctrl, 0); seq->rtp_write(mt, c.ctrl + 4, c.start_bd); }
        for (auto& c : MT_Y_CH) { seq->rtp_write(mt, c.ctrl, 0); seq->rtp_write(mt, c.ctrl + 4, c.start_bd); }
    }
}

/// \brief every dq core's rows per core row (between two jobs of one run: the cores
///        are parked on the next job's first weights, and read it once they are in)
void set_core_m(npu_sequence* seq, uint32_t m) {
    for (int r = 0; r < ROWS; r++)
        for (int c = 0; c < DQ_COLS; c++) write_reg(seq, r + 2, c, RTP_ADDR + 4 * RTP_DQ_M, m / 16);
}

/// \brief shim DMA of one core pair's GLU weights: [up block | gate block] per column
///        block, the up rows' first block at `up` and the gate rows' at `gate` (bytes
///        into the weight buffer), both in the `pairs` order (row block rb's column
///        block cb at (rb / 2) 2 bpr + 2 cb + rb % 2). A Q4_K block (1184 words) is
///        longer than a DMA wrap (1024), so each moves as two halves; the column
///        blocks are the iteration.
void glu_gather_dma(npu_sequence* seq, npu_tiles tile, npu_bd_id bd, size_t up, size_t gate, uint32_t Din) {
    const size_t bb = get_quantization_byte_size((size_t)QXNX_ROW_BLOCK_SIZE * QXNX_COL_BLOCK_SIZE, flm_q4k);
    const uint32_t bpr = Din / QXNX_COL_BLOCK_SIZE;
    assert(bpr < 64 && bb % 8 == 0 && gate > up);
    seq->npu_dma_memcpy_nd(sizeof(char), 2, MM2S, tile, bd, it_channel_1,
        {0, 0, 0, (uint32_t)up},
        {bpr, 2, 2, (uint32_t)(bb / 2)},
        {(uint32_t)(2 * bb), (uint32_t)(gate - up), (uint32_t)(bb / 2), 1}, -1, 0, false, aggressive_cache);
}

/// \brief one attention run: buffers arg 0 = o, 1 = q, 2 = the layer's KV cache
///        ([K col0][K col1][V col0][V col1], MAX_L x 2 heads x DH each).
///        gen_attn_run of FLM_Xclbin/Flint/prefill_overlay/host/overlay_host.hpp:
///        all 8 columns (4 CUs), the overlay's switch + RTP blocks in front.
/// \param window a key k is kept iff q - k < window (MAX_L: plain causal)
/// \param sinks the layer's Heads sinks (logit units)
void gen_attn_seq(npu_sequence* seq, int from, uint32_t L_begin, uint32_t L_wanted, int MAX_L, int window, int DH,
                  int Heads, int KV_Heads, int heads_per_col, const float* sinks) {
    // 4 CUs of 2 columns; CUs 2h, 2h + 1 (columns 4h .. 4h + 3) share the K / V stream of shim 4h + 3
    npu_tiles IT[4][2] = {{IT0, IT1}, {IT2, IT3}, {IT4, IT5}, {IT6, IT7}};
    const int lc = 16;
    const int num_cu = 4;
    const int q_per_kv = Heads / KV_Heads;
    const int Q_chunks = L_wanted / (lc * 8);
    const size_t KV_CACHE_SIZE = (size_t)MAX_L * 2 * KV_Heads * DH;
    assert(L_wanted % (lc * 8) == 0 && Heads % num_cu == 0 && q_per_kv % 2 == 0 && Heads / num_cu <= AT_SINK_WORDS);

    seq->clear_cmds();
    const bool switched = from != flint_prefill_overlay::OP_ATTN;
    if (switched) gen_switch(seq, flint_prefill_overlay::OP_ATTN, from);
    // call h of column c's cores runs head h * 4 + c / 2 (CU c / 2)
    for (int r = 0; r < ROWS; r++)
        for (int c = 0; c < ATTN_COLS; c++)
            for (int h = 0; h < Heads / num_cu; h++)
                write_reg(seq, r + 2, c, RTP_ADDR + 4 * (RTP_AT_SINK + h), std::bit_cast<uint32_t>(sinks[h * num_cu + c / 2]));
    // one attn() call per head round
    gen_dispatch(seq, flint_prefill_overlay::OP_ATTN, Heads / num_cu, switched, ATTN_COLS,
                 {{RTP_AT_L_BEGIN, L_begin}, {RTP_AT_L_CHUNKS, (uint32_t)Q_chunks}, {RTP_AT_WINDOW, (uint32_t)window}});

    const int data_per_round = lc * 8;
    for (int head = 0; head < Heads / num_cu; head++) {
        for (int round = 0; round < Q_chunks; round++) {
            const int Lq_current = L_begin + round * data_per_round;
            // what the kernel reads: whole blocks from the 128 boundary at or before the
            // first key a row of the round sees (the same keys per block wherever a chunk
            // starts, so a resumed prompt matches one prefilled whole bit for bit)
            const int kv_begin = std::max(Lq_current - window + 1, 0) / data_per_round * data_per_round;
            const int kv_length = (Lq_current + 2 * data_per_round - 1 - kv_begin) / data_per_round * data_per_round;
            const int bd_offset = (round % 2) * 8;
            for (int cu = 0; cu < num_cu; cu++) {
                const int head_offset = head * num_cu + cu;
                for (int col = 0; col < 2; col++) {
                    const size_t y_offset = (size_t)head_offset * DH + (size_t)(round * data_per_round + col * lc * 4) * DH * Heads;
                    seq->npu_dma_memcpy_nd(2, 0, S2MM, IT[cu][col], (npu_bd_id)(bd_offset + 0), it_channel_0,
                        {0, 0, 0, (uint32_t)y_offset}, {1, 1, (uint32_t)4 * lc, (uint32_t)DH},
                        {0, 0, (uint32_t)DH * Heads, 1}, -1, 0, true);
                }
                const size_t q_offset = (size_t)head_offset * DH + (size_t)round * data_per_round * DH * Heads;
                seq->npu_dma_memcpy_nd(2, 1, MM2S, IT[cu][0], (npu_bd_id)(bd_offset + 1), it_channel_0,
                    {0, 0, 0, (uint32_t)q_offset}, {1, 1, (uint32_t)lc * 4, (uint32_t)DH},
                    {0, 0, (uint32_t)DH * Heads, 1}, -1, 0, false);
                seq->npu_dma_memcpy_nd(2, 1, MM2S, IT[cu][0], (npu_bd_id)(bd_offset + 2), it_channel_1,
                    {0, 0, 0, (uint32_t)(q_offset + (size_t)lc * 4 * DH * Heads)}, {1, 1, (uint32_t)lc * 4, (uint32_t)DH},
                    {0, 0, (uint32_t)DH * Heads, 1}, -1, 0, false);
            }
            // per half of the array, both CUs' q heads share one KV head (GQA): its column
            // block and half of the row, from shim 4h + 3. A BD size is at most 1024, so
            // past 1024 blocks (128K keys) the rows go 128 g at a time and the nb % g
            // blocks left over in a second BD (bd + 5, + 6); the stream is the same.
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
                const int kv_head = (head * num_cu + 2 * half) / q_per_kv;
                const size_t k_offset = (size_t)(kv_head / heads_per_col) * MAX_L * DH * heads_per_col
                                        + (size_t)(kv_head % heads_per_col) * DH + (size_t)kv_begin * DH * heads_per_col;
                const size_t v_offset = k_offset + KV_CACHE_SIZE / 2;
                seq->npu_dma_memcpy_nd(2, 2, MM2S, IT[2 * half + 1][1], (npu_bd_id)(bd_offset + 3), it_channel_0,
                    {0, 0, 0, (uint32_t)k_offset}, kv_size, kv_stride, -1, 0, false);
                if (rest)
                    seq->npu_dma_memcpy_nd(2, 2, MM2S, IT[2 * half + 1][1], (npu_bd_id)(bd_offset + 5), it_channel_0,
                        {0, 0, 0, (uint32_t)(k_offset + rest_offset)}, rest_size, rest_stride, -1, 0, false);
                seq->npu_dma_memcpy_nd(2, 2, MM2S, IT[2 * half + 1][1], (npu_bd_id)(bd_offset + 4), it_channel_1,
                    {0, 0, 0, (uint32_t)v_offset}, kv_size, kv_stride, -1, 0, false);
                if (rest)
                    seq->npu_dma_memcpy_nd(2, 2, MM2S, IT[2 * half + 1][1], (npu_bd_id)(bd_offset + 6), it_channel_1,
                        {0, 0, 0, (uint32_t)(v_offset + rest_offset)}, rest_size, rest_stride, -1, 0, false);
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

/// \brief the rows per core row (m) and 4 x m row blocks a dequant_mm of `rows` rows runs
///        with: the fewest blocks of at most 512 rows, m as small as covers them. A re-arm
///        costs ~50 us, so below ~128 rows saved the plain m = 128 blocks are faster.
flint_prefill_overlay::dq_geometry pick_geometry(uint32_t rows) {
    assert(rows > 0);
    flint_prefill_overlay::dq_geometry g;
    g.blocks = (rows + 511) / 512;
    g.m = 16 * ((rows + g.blocks * 64 - 1) / (g.blocks * 64));
    g.covered = g.blocks * 4 * g.m;
    if (g.blocks * 512 - g.covered < 128) { g.m = 128; g.covered = g.blocks * 512; }
    return g;
}

/// \brief dequant_mm runs back to back in one sequence: for each job,
///        y[row .. row + covered][Dy] = x[row .. row + covered][Din] W^T, W Q4_K (relaid
///        blocks) at the job's w, covered = dq_rows(rows). Buffers: arg 0 = y,
///        1 = x, 2 = the weight buffer. One job is the plain single run.
/// \note gen_dq_run of FLM_Xclbin/Flint/prefill_overlay/host/overlay_host.hpp with
///       many jobs. Core column c of 8 takes 64 output rows (32 GLU channels); the 4 cores
///       of a column split the 4 m rows of a block. The cores only count rounds (RTP
///       calls), so the jobs' rounds follow each other, ping-ponging their BDs as within
///       one job. Jobs go by m, largest first: a change of m waits for the rounds in
///       flight, gives the cores the new m (each reads it once its next weights are in)
///       and re-arms the memtiles.
/// \note A job's weight is `pairs` (slot_bytes 0: the attention, dense and shared
///       weights; 64-row chunks chunk_stride apart) or routed `slots`: within a slot
///       the 64-row chunks alternate between its two channel streams, so 64 output
///       rows come from one stream (see w_chunk below). With slot_rows 0 the slots
///       stack the columns instead (an expert's down: K 512 = 2 slots x 256), and
///       each chunk is gathered from every slot.
/// \param glu the fused GLU (act 3): y = silu(gate) * up, Dy = Dout / 2; W's up and gate
///        rows interleave in pieces of each job's glu_piece rows
void gen_dq_seq(npu_sequence* seq, int from, const std::vector<flint_prefill_overlay::dq_job>& jobs,
                uint32_t Din, uint32_t Dout, bool glu) {
    static constexpr npu_tiles IT[8] = {IT0, IT1, IT2, IT3, IT4, IT5, IT6, IT7};
    static constexpr uint32_t desired_k = 512;   // kernel/dq/common.hpp NPU_K_TILE
    static constexpr uint32_t desired_n = 64;
    const uint32_t columns = DQ_COLS;
    const int K_div_k = Din / desired_k;
    const int N_div_n = Dout / desired_n / columns;
    assert(Din % desired_k == 0 && Dout % (desired_n * columns) == 0 && !jobs.empty());
    const uint32_t Dy = glu ? Dout / 2 : Dout;                                       // row pitch of y
    const uint32_t pass_cols = glu ? desired_n * columns / 2 : desired_n * columns;  // y columns per pass
    const uint32_t half_cols = pass_cols / 2;                                        // per memtile group

    // by m, largest first (stable: equal m keep their order)
    std::vector<int> order(jobs.size());
    std::vector<flint_prefill_overlay::dq_geometry> geo(jobs.size());
    int calls = 0;
    for (size_t k = 0; k < jobs.size(); k++) {
        order[k] = (int)k;
        geo[k] = pick_geometry((uint32_t)jobs[k].rows);
        calls += (int)geo[k].blocks * N_div_n;
    }
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return geo[a].m > geo[b].m; });

    seq->clear_cmds();
    const bool switched = from != flint_prefill_overlay::OP_DQ;
    if (switched) gen_switch(seq, flint_prefill_overlay::OP_DQ, from);
    uint32_t cur_m = geo[order[0]].m;
    if (glu) rtm_rearm(seq, cur_m, RTM_Y_GLU); else if (cur_m != 128) rtm_rearm(seq, cur_m, RTM_Y_PLAIN);
    // every core computes one m x 64 tile per round
    gen_dispatch(seq, flint_prefill_overlay::OP_DQ, calls, switched, DQ_COLS,
                 {{RTP_DQ_K_DIV_K, (uint32_t)K_div_k}, {RTP_DQ_M, cur_m / 16}, {RTP_DQ_ACT, glu ? DQ_ACT_GLU : 0u}});

    auto w_bytes = [](size_t elems) { return get_quantization_byte_size(elems, flm_q4k); };
    const size_t chunk_bytes = w_bytes((size_t)desired_n * Din);   // the 64 rows of one array column
    const size_t bb = w_bytes((size_t)QXNX_ROW_BLOCK_SIZE * QXNX_COL_BLOCK_SIZE);
    const uint32_t bpr = Din / QXNX_COL_BLOCK_SIZE;

    // a round's y rows are written when the rounds after it have been issued: at most
    // three rounds in flight (with two the array waits on every round's setup; a fourth
    // gains nothing), each BD set (round % 3: a tile's y, w and x BDs) reused only once
    // its round is out
    constexpr int in_flight = 3;
    int round = 0, outstanding = 0;
    auto wait_round = [&] {
        for (int r = 0; r < 4; r++) {
            seq->npu_dma_wait(IT[r], S2MM, it_channel_0);
            seq->npu_dma_wait(IT[r + 4], S2MM, it_channel_0);
        }
        outstanding--;
    };
    for (int k : order) {
        const flint_prefill_overlay::dq_job& job = jobs[k];
        const uint32_t m = geo[k].m;
        if (m != cur_m) {
            while (outstanding > 0) wait_round();
            set_core_m(seq, m);
            rtm_rearm(seq, m, glu ? RTM_Y_GLU : RTM_Y_PLAIN);
            cur_m = m;
        }
        const flint_prefill_overlay::dq_weight& w = job.w;
        const bool slots = w.slot_bytes != 0;
        const bool k_slots = slots && w.slot_rows == 0;
        assert(!k_slots || (Din / QXNX_COL_BLOCK_SIZE <= 64 && !glu));
        /// where array column `c` of pass `j` finds its 64 rows (chunk g = j * columns + c).
        /// pairs keep a chunk's 64 rows contiguous (2 row blocks x every column block).
        /// In a slot the row blocks go [ch0 ch0 ch1 ch1] in fours, so its chunk g' lands
        /// in channel g' % 2 as that channel's g' / 2'th chunk. k_slots: slot 0's part
        /// of the chunk (2 blocks), the other slots' slot_bytes on (see k_slot_dma).
        auto w_chunk = [&](int j, uint32_t c) {
            const size_t g = (size_t)j * columns + c;
            if (!slots) return w.offset + (w.chunk_stride ? w.chunk_stride : chunk_bytes) * g;
            if (k_slots) return w.offset + (g % 2) * w.channel_bytes + 2 * bb * (g / 2);
            const size_t cps = (size_t)w.slot_rows / desired_n;   // chunks per slot
            const size_t s = g / cps, gs = g % cps;
            return w.offset + s * w.slot_bytes + (gs % 2) * w.channel_bytes + chunk_bytes * (gs / 2);
        };
        /// GLU: the first up and gate row blocks of hidden channels 32 u .. 32 u + 31.
        /// pairs: [up piece | gate piece] repeated, row block rb at (rb / 2) 2 bpr + rb % 2.
        /// slots (pieces of 64 = one chunk, 256 hidden channels a slot): up piece p is the
        /// slot's chunk 2 p (channel 0's chunk p), its gate piece chunk 2 p + 1 (channel
        /// 1's chunk p), in pairs order.
        auto glu_rows = [&](uint32_t u) {
            const uint32_t r = QXNX_ROW_BLOCK_SIZE * u;
            if (!slots) {
                const uint32_t piece = (uint32_t)job.glu_piece;
                auto block_of = [&](uint32_t row) {
                    const uint32_t rb = row / QXNX_ROW_BLOCK_SIZE;
                    return w.offset + ((size_t)(rb / 2) * 2 * bpr + rb % 2) * bb;
                };
                const uint32_t up_row = 2 * piece * (r / piece) + r % piece;
                return std::make_pair(block_of(up_row), block_of(up_row + piece));
            }
            assert(job.glu_piece == (int)desired_n && w.slot_rows > 0);
            const uint32_t per_slot = (uint32_t)w.slot_rows / 2;   // hidden channels of a slot
            const uint32_t s = r / per_slot, rs = r % per_slot;
            const size_t up = w.offset + s * w.slot_bytes + chunk_bytes * (rs / desired_n)
                            + (size_t)((rs % desired_n) / QXNX_ROW_BLOCK_SIZE) * bb;
            return std::make_pair(up, up + w.channel_bytes);
        };
        /// k_slots: a chunk is, per slot (= column block), its 2 row blocks, each moved
        /// as two halves (a block is longer than a DMA wrap)
        auto k_slot_dma = [&](npu_tiles tile, npu_bd_id bd, size_t first) {
            seq->npu_dma_memcpy_nd(sizeof(char), 2, MM2S, tile, bd, it_channel_1,
                {0, 0, 0, (uint32_t)first},
                {bpr, 2, 2, (uint32_t)(bb / 2)},
                {(uint32_t)w.slot_bytes, (uint32_t)bb, (uint32_t)(bb / 2), 1}, -1, 0, false, aggressive_cache);
        };

        for (uint32_t i = 0; i < geo[k].blocks; i++) {
            for (int j = 0; j < N_div_n; j++, round++) {
                const int bd_offset = (round % in_flight) * 3;
                const uint32_t row = job.row + i * m * 4;
                const uint32_t y_offset = row * Dy + j * pass_cols;
                const uint32_t x_offset = row * Din;
                const npu_bd_id y_bd_0 = npu_bd_id(0 + bd_offset), y_bd_1 = npu_bd_id(0 + bd_offset);
                const npu_bd_id x_bd = npu_bd_id(2 + bd_offset);
                const npu_bd_id w_bd_0 = npu_bd_id(1 + bd_offset), w_bd_1 = npu_bd_id(1 + bd_offset);
                for (uint32_t col = 0; col < 4; col++) {
                    if (glu) {
                        const auto a = glu_rows(columns * j + col), b = glu_rows(columns * j + col + 4);
                        glu_gather_dma(seq, IT[col], w_bd_0, a.first, a.second, Din);
                        glu_gather_dma(seq, IT[col + 4], w_bd_1, b.first, b.second, Din);
                    } else if (k_slots) {
                        k_slot_dma(IT[col], w_bd_0, w_chunk(j, col));
                        k_slot_dma(IT[col + 4], w_bd_1, w_chunk(j, col + 4));
                    } else {
                        seq->npu_dma_memcpy_nd(sizeof(char), 2, MM2S, IT[col], w_bd_0, it_channel_1,
                            {0, 0, 0, (uint32_t)w_chunk(j, col)}, {1, 1, 1, (uint32_t)chunk_bytes},
                            {0, 0, 0, 1}, -1, 0, false, aggressive_cache);
                        seq->npu_dma_memcpy_nd(sizeof(char), 2, MM2S, IT[col + 4], w_bd_1, it_channel_1,
                            {0, 0, 0, (uint32_t)w_chunk(j, col + 4)}, {1, 1, 1, (uint32_t)chunk_bytes},
                            {0, 0, 0, 1}, -1, 0, false, aggressive_cache);
                    }
                    seq->npu_dma_memcpy_nd(2, 0, S2MM, IT[col], y_bd_0, it_channel_0,
                        {0, 0, 0, (uint32_t)(y_offset + col * m * Dy)},
                        {1, 1, m, half_cols}, {0, 0, Dy, 1}, -1, 0, true);
                    seq->npu_dma_memcpy_nd(2, 0, S2MM, IT[col + 4], y_bd_1, it_channel_0,
                        {0, 0, 0, (uint32_t)(y_offset + col * m * Dy + half_cols)},
                        {1, 1, m, half_cols}, {0, 0, Dy, 1}, -1, 0, true);
                    seq->npu_dma_memcpy_nd(2, 1, MM2S, IT[2 * col], x_bd, it_channel_0,
                        {0, 0, 0, x_offset + col * m * Din},
                        {1, (uint32_t)K_div_k, m, desired_k}, {0, desired_k, Din, 1}, -1, 0, false);
                }
                if (++outstanding == in_flight) wait_round();
            }
        }
    }
    while (outstanding > 0) wait_round();
    // leave the switch's configuration behind (the cores get m with every run)
    if (glu) rtm_rearm(seq, 128, RTM_Y_RESTORE); else if (cur_m != 128) rtm_rearm(seq, 128, RTM_Y_PLAIN);
    seq->cmds2seq();
}

int round_up(int x, int m) { return (x + m - 1) / m * m; }

// FLINT_FAKE_FAIL_AT=<n>[,<n>...]: the n-th overlay run of the process (0-based) reports a failure
bool fake_fail() {
    static const std::set<long> at = [] {
        std::set<long> s;
        const char* p = std::getenv("FLINT_FAKE_FAIL_AT");
        while (p && *p) {
            char* end = nullptr;
            const long n = std::strtol(p, &end, 10);
            if (end == p) break;
            s.insert(n);
            p = *end ? end + 1 : end;
        }
        return s;
    }();
    static std::atomic<long> runs{0};
    if (at.empty()) return false;
    return at.count(runs++) > 0;
}

/// \brief after an overlay run of `what` ended with `st`: nothing to do if it completed.
///        Otherwise the driver ended it (timeout) and reset the array, so the configuration
///        written into it is gone: forget it (`configured`) and run again from a full switch
///        (`again()`, which builds its run from OP_NONE). A second failure throws.
template <typename Again>
void run_again_on_failure(const char* what, ert_cmd_state st, int& configured, Again again) {
    if (fake_fail()) st = ERT_CMD_STATE_TIMEOUT;
    if (st == ERT_CMD_STATE_COMPLETED) return;
    std::string detail;
    std::swap(detail, flm::npu::ert_failure_detail());
    std::cerr << "[flint] prefill overlay run " << what << " ended with state " << (int)st
              << (detail.empty() ? "" : " (" + detail + ")") << ", not completed: running it again from a full switch"
              << std::endl;
    configured = flint_prefill_overlay::OP_NONE;
    st = again();
    if (st != ERT_CMD_STATE_COMPLETED) {
        std::string message = std::string("flint_prefill_overlay: run ") + what + " failed twice (state "
                            + std::to_string((int)st) + ")";
        if (!flm::npu::ert_failure_detail().empty()) {
            message += ": " + flm::npu::ert_failure_detail();
            flm::npu::ert_failure_detail().clear();
        }
        throw std::runtime_error(message);
    }
}
}  // namespace

flint_prefill_overlay::flint_prefill_overlay(npu_xclbin_manager* npu, const std::string& xclbin, const flint_desc& desc)
    : desc(desc) {
    mgr = npu->register_xclbin(xclbin);
    buf_owner = mgr->create_app();
    batch_slots(1);
    q_buf = buf_owner.create_bo_buffer<bf16>((size_t)MAX_ROWS * desc.DQ);
    o_buf = buf_owner.create_bo_buffer<bf16>((size_t)MAX_ROWS * desc.DQ);
    q_buf.memset((bf16)0.0f);
}

void flint_prefill_overlay::prepare_attention(int L, int pos0, uint32_t MAX_L) {
    attn_chunk++;   // every layer's run is written again
    // padded q rows are zeros; their output rows are dropped
    const int L_pad = round_up(L, ATTN_ROWS_PER_ROUND);
    if (L_pad > MAX_ROWS || pos0 + L > (int)MAX_L) {
        throw std::runtime_error("flint_prefill_overlay: chunk of " + std::to_string(L) + " rows at " + std::to_string(pos0)
                                 + " does not fit (" + std::to_string(MAX_ROWS) + " rows, KV cache " + std::to_string(MAX_L) + ")");
    }
    // The last round reads KV rows up to the 128 boundary past its own 128 q rows,
    // at most this far past the cache: the last block's zero tail must cover it.
    const int last_q = pos0 + L_pad - ATTN_ROWS_PER_ROUND;
    const int kv_end = (last_q + 2 * ATTN_ROWS_PER_ROUND - 1) / ATTN_ROWS_PER_ROUND * ATTN_ROWS_PER_ROUND;
    assert(kv_end <= (int)(MAX_L + flint_desc::KV_TAIL_ROWS));
    (void)kv_end;
    attn_L = L;
    attn_L_pad = L_pad;
    attn_pos0 = pos0;
    attn_MAX_L = MAX_L;
    // q rows past L (padding) only have to be finite
    std::fill(q_buf.data() + (size_t)L * desc.DQ, q_buf.data() + (size_t)attn_L_pad * desc.DQ, (bf16)0.0f);
}

int flint_prefill_overlay::attn_rows(int rows) { return round_up(rows, ATTN_ROWS_PER_ROUND); }

void flint_prefill_overlay::attention(bf16* out, const bf16* q, int q_stride, buffer<bf16>& kv_cache, int layer,
                                      const float* sinks, bool sliding, buffer<bf16>* obo) {
    const size_t DQ = desc.DQ;
    buffer<bf16>& O = obo ? *obo : o_buf;
    assert(O.size() >= (size_t)attn_L_pad * DQ);
    stopwatch sw;
    flint_cpu::copy_rows(q_buf.data(), DQ, q, (size_t)q_stride, attn_L, DQ * sizeof(bf16));
    sw.lap(copy_us);
    // the buffer holds MAX_ROWS, this chunk is smaller -- and the exact form is what
    // makes that true of the flush too (sync_to_device(elems) widens to the whole bo)
    q_buf.sync_range_to_device_exact(0, (size_t)attn_L_pad * DQ * sizeof(bf16));
    sw.lap(sync_us);

    // The layer's run, written again for a new chunk or another op the array comes
    // from (the switch is part of the run). The sinks are RTP writes in the run
    // itself: on HRX nothing written by an earlier run can be relied on.
    while ((int)attn_slots.size() <= layer) {
        auto a = std::make_unique<attn_slot>();
        a->app = mgr->create_app();
#if !defined(FLM_USE_HRX)
        a->app.set_elf_writer([](const uint32_t* w, size_t n) {
            return launch::txn::to_elf(std::vector<uint32_t>(w, w + n));
        });
#endif
        attn_slots.push_back(std::move(a));
    }
    attn_slot& a = *attn_slots[layer];
    auto run = [&]() {
        if (a.chunk != attn_chunk || a.from != configured) {
            const int window = sliding ? (int)desc.sliding_window : (int)attn_MAX_L;
            gen_attn_seq(a.app.seq(), configured, attn_pos0, attn_L_pad, attn_MAX_L, window, desc.DH, desc.num_heads,
                         desc.num_kv_heads, desc.num_kv_heads / flint_desc::ATTN_COLS, sinks);
            a.app.update_ctrl_seq();
            a.chunk = attn_chunk;
            a.from = configured;
        }
        return a.app.run_for_state(O, q_buf, kv_cache);
    };
    sw.reset();
    run_again_on_failure("attention", run(), configured, run);
    configured = after(OP_ATTN);
    sw.lap(attn_us, "submit", "attention run");

    // Bound directly, the rows are the next run's input as they stand: no invalidate,
    // no copy, and no h2d flush on the way back in -- they never reach the host.
    if (obo) return;
    o_buf.sync_range_from_device_exact(0, (size_t)attn_L_pad * DQ * sizeof(bf16));
    sw.lap(sync_us, "submit", "sync attn out");
    flint_cpu::copy_rows(out, DQ, o_buf.data(), DQ, attn_L, DQ * sizeof(bf16));
    sw.lap(copy_us);
}

void flint_prefill_overlay::_ensure_mm_buffers(size_t x_elems, size_t y_elems) {
    // A reallocation only changes which buffer a run is called with, never the
    // run itself (the buffers are call arguments), so dq_runs stays valid.
    if (mm_x.size() < x_elems) mm_x = buf_owner.create_bo_buffer<bf16>(x_elems);
    if (mm_y.size() < y_elems) mm_y = buf_owner.create_bo_buffer<bf16>(y_elems);
}

void flint_prefill_overlay::dequant_mm(bf16* y, const bf16* x, int L, buffer<u8>& weights,
                                        const dq_weight& w, int Din, int Dout, int glu_piece,
                                        buffer<bf16>* ybo, buffer<bf16>* xbo, bool x_on_device) {
    if (L <= 0) return;
    if (!fits(Din, Dout)) {
        throw std::runtime_error("flint_prefill_overlay: dequant_mm " + std::to_string(Din) + " -> "
                                 + std::to_string(Dout) + " is not a shape the overlay takes");
    }
    const int L_pad = dq_rows(L);
    const int Dy = glu_piece ? Dout / 2 : Dout;
    // a side the caller gave us a device buffer for needs no staging buffer at all
    _ensure_mm_buffers(xbo ? 0 : (size_t)L_pad * Din, ybo ? 0 : (size_t)L_pad * Dy);
    buffer<bf16>& X = xbo ? *xbo : mm_x;
    buffer<bf16>& Y = ybo ? *ybo : mm_y;
    assert(X.size() >= (size_t)L_pad * Din && Y.size() >= (size_t)L_pad * Dy);

    // the padding rows only have to be finite; their output rows are dropped
    stopwatch sw;
    if (!x_on_device) {
        if (!xbo) flint_cpu::copy_rows(X.data(), (size_t)Din, x, (size_t)Din, L, Din * sizeof(bf16));
        std::fill(X.data() + (size_t)L * Din, X.data() + (size_t)L_pad * Din, (bf16)0.0f);
        sw.lap(copy_us);
        // really not the whole allocation: it is sized for the largest call, and the
        // routed experts are the smallest. sync_to_device(elems) widens to the whole
        // buffer (buffer.hpp), so the exact form is what the comment always meant.
        X.sync_range_to_device_exact(0, (size_t)L_pad * Din * sizeof(bf16));
        sw.lap(sync_us);
    }

    // the switch (if any) is part of the run, so the op the array comes from is part of the key
    auto run = [&]() {
        const dq_key key{L_pad, Din, Dout, configured, glu_piece, w};
        auto it = dq_runs.find(key);
        if (it == dq_runs.end()) {
            if (dq_runs.size() >= MAX_DQ_RUNS) dq_runs.clear();
            npu_app app = mgr->create_app();
            gen_dq_seq(app.seq(), configured, {{0, L, w, glu_piece}}, (uint32_t)Din, (uint32_t)Dout, glu_piece != 0);
            it = dq_runs.emplace(key, std::move(app)).first;
        }
        return it->second.run_for_state(Y, X, weights);
    };
    sw.reset();
    run_again_on_failure("dequant_mm", run(), configured, run);
    configured = after(OP_DQ);
    sw.lap(mm_us, "submit", "dequant_mm run");

    Y.sync_range_from_device_exact(0, (size_t)L_pad * Dy * sizeof(bf16));
    sw.lap(sync_us, "submit", "sync mm out");
    if (!ybo) flint_cpu::copy_rows(y, (size_t)Dy, Y.data(), (size_t)Dy, L, Dy * sizeof(bf16));
    sw.lap(copy_us);
}

buffer<bf16>& flint_prefill_overlay::batch_buffer(int index, size_t elems) {
    if (index >= 2) {
        while ((int)batch_extra.size() <= index - 2) batch_extra.push_back(std::make_unique<buffer<bf16>>());
    }
    buffer<bf16>& b = index == 0 ? mm_x : index == 1 ? mm_y : *batch_extra[index - 2];
    if (b.size() < elems) {
        b = buf_owner.create_bo_buffer<bf16>(elems);
        b.sync_to_device();
    }
    return b;
}

void flint_prefill_overlay::batch_slots(int n) {
    while ((int)slots.size() < n) {
        auto s = std::make_unique<batch_slot>();
        s->app = mgr->create_app();
#if !defined(FLM_USE_HRX)
        // a batch's sequence changes every call: build its kernel with the direct ELF
        // writer, several times faster than aiebu (the other runs are built once)
        s->app.set_elf_writer([](const uint32_t* w, size_t n) {
            return launch::txn::to_elf(std::vector<uint32_t>(w, w + n));
        });
#endif
        slots.push_back(std::move(s));
    }
}

int flint_prefill_overlay::dq_rows(int rows) { return (int)pick_geometry((uint32_t)rows).covered; }

void flint_prefill_overlay::prepare_batch(int slot, const std::vector<dq_job>& jobs, int Din, int Dout, int from,
                                                 bool glu) {
    if (!fits(Din, Dout)) {
        throw std::runtime_error("flint_prefill_overlay: dequant_mm_batch " + std::to_string(Din) + " -> "
                                 + std::to_string(Dout) + " is not a shape the overlay takes");
    }
    // a run made again (run_batch) writes its slot on the NPU thread, maybe while the
    // writer thread writes another
    std::lock_guard<std::mutex> lock(prepare_mutex);
    batch_slot& s = *slots.at(slot);
    size_t rows = 0;
    for (const dq_job& job : jobs) rows = std::max(rows, (size_t)job.row + dq_rows(job.rows));
    s.x_elems = rows * Din;
    s.y_elems = rows * (glu ? Dout / 2 : Dout);
    s.from = from;
    if (&s.jobs != &jobs) s.jobs = jobs;
    s.Din = Din;
    s.Dout = Dout;
    s.glu = glu;
    if (jobs.empty()) return;

    // A batch's jobs (experts, their token counts) change with every prompt, so its
    // sequence is written for each call into the slot's reused app: the app rebuilds
    // its kernel when the sequence changes.
    using clk = std::chrono::steady_clock;
    auto t = clk::now();
    auto lap = [&](double& acc, const char* what) {
        const auto now = clk::now();
        acc += std::chrono::duration<double, std::micro>(now - t).count();
        hrx::tracer().slice("writer", what, t, now);   // FLINT_TRACE
        t = now;
    };
    // FLINT_SEQ_PROBE=1: how much of a run's control code is the op-configuration
    // write. On HRX after() is OP_NONE, so `switched` is true for EVERY run and a
    // full switch (reset every channel, rewrite both ops' BDs) rides on each one.
    // Generates the same batch from OP_DQ too and reports both sizes; the sequence
    // left in the slot is the real one, so this only costs a second generation.
    if (std::getenv("FLINT_SEQ_PROBE")) {
        static std::once_flag once;
        std::call_once(once, [&] {
            gen_dq_seq(s.app.seq(), OP_DQ, jobs, (uint32_t)Din, (uint32_t)Dout, glu);
            const size_t kept = s.app.seq()->dump().second;
            gen_dq_seq(s.app.seq(), OP_NONE, jobs, (uint32_t)Din, (uint32_t)Dout, glu);
            const size_t full = s.app.seq()->dump().second;
            std::cerr << "[flint seq] batch control words: from OP_NONE " << full << ", from OP_DQ " << kept
                      << " -> the switch is " << full - kept << " words ("
                      << (full ? 100.0 * (double)(full - kept) / (double)full : 0.0) << "%)" << std::endl;
        });
    }
    gen_dq_seq(s.app.seq(), from, jobs, (uint32_t)Din, (uint32_t)Dout, glu);
    lap(seq_us, "sequence");
    s.app.update_ctrl_seq();
    lap(elf_us, "ELF");
}

hrx::run flint_prefill_overlay::submit_batch(int slot, buffer<bf16>& y, buffer<bf16>& x, buffer<u8>& weights,
                                              unsigned sync, bool wait_this_only) {
    batch_slot& s = *slots.at(slot);
    if (s.x_elems == 0) return hrx::run();
    if (s.from != configured) {
        throw std::logic_error("flint_prefill_overlay: batch run prepared for another op of the array");
    }
    assert(x.size() >= s.x_elems && y.size() >= s.y_elems);
    stopwatch sw;
    if (sync & SYNC_X) x.sync_to_device(s.x_elems);
    sw.lap(sync_us, "submit", "sync x");
    hrx::run r = s.app.start_for_state(wait_this_only, y, x, weights);
    configured = after(OP_DQ);
    sw.lap(run_us, "submit", "submit");
    return r;
}

void flint_prefill_overlay::complete_batch(int slot, buffer<bf16>& y, buffer<bf16>& x, buffer<u8>& weights,
                                            unsigned sync, hrx::run& r) {
    batch_slot& s = *slots.at(slot);
    if (s.x_elems == 0) return;
    stopwatch sw;
    // The retry has to be synchronous: it re-runs from a full switch, and after a
    // failure HRX has rebuilt its contexts, so nothing else may be in flight. The
    // caller drains the pipeline before calling this on a run it means to retry.
    run_again_on_failure("dequant_mm batch", r.wait(), configured, [&]() {
        prepare_batch(slot, s.jobs, s.Din, s.Dout, configured, s.glu);   // from a full switch now
        return s.app.run_for_state(y, x, weights);
    });
    configured = after(OP_DQ);
    sw.lap(run_us, "submit", "run");
    if (sync & SYNC_Y) y.sync_from_device(s.y_elems);
    sw.lap(sync_us, "submit", "sync y");
}

void flint_prefill_overlay::run_batch(int slot, buffer<bf16>& y, buffer<bf16>& x, buffer<u8>& weights,
                                             unsigned sync) {
    batch_slot& s = *slots.at(slot);
    if (s.x_elems == 0) return;
    if (s.from != configured) {
        throw std::logic_error("flint_prefill_overlay: batch run prepared for another op of the array");
    }
    assert(x.size() >= s.x_elems && y.size() >= s.y_elems);
    stopwatch sw;
    if (sync & SYNC_X) x.sync_to_device(s.x_elems);
    sw.lap(sync_us, "submit", "sync x");
    run_again_on_failure("dequant_mm batch", s.app.run_for_state(y, x, weights), configured, [&]() {
        prepare_batch(slot, s.jobs, s.Din, s.Dout, configured, s.glu);   // from a full switch now
        return s.app.run_for_state(y, x, weights);
    });
    configured = after(OP_DQ);
    sw.lap(run_us, "submit", "run");
    if (sync & SYNC_Y) y.sync_from_device(s.y_elems);
    sw.lap(sync_us, "submit", "sync y");
}

void flint_prefill_overlay::dequant_mm_batch(buffer<bf16>& y, buffer<bf16>& x, const std::vector<dq_job>& jobs,
                                                    buffer<u8>& weights, int Din, int Dout, bool glu) {
    prepare_batch(0, jobs, Din, Dout, configured, glu);
    run_batch(0, y, x, weights);
}


