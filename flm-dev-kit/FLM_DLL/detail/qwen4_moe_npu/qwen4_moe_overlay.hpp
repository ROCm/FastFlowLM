// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

// Host side of the Qwen4 prefill overlay (FLM_Xclbin/Qwen4/prefill_overlay, host/overlay_host.hpp; its
// README has the design): configure the array for the dequant_mm op and the instruction sequence of a
// batch of dequant_mm jobs.
//
// A run = [switch, if the array is not configured for dq] + per-core RTP block + "go"
// (op lock = 1) + the jobs' shim DMAs. The weights are read in place from the decode
// engine's buffers (qwen4_moe_decode.cpp): the routed experts' Q4_K units and the dense
// rounds' Q8_0 half-block units, no second copy.
#pragma once
#include <set>
#include <algorithm>
#include <cassert>
#include <climits>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
#include "npu_utils/npu_utils.hpp"
#include "qwen4_moe_xbfp.hpp"

namespace q4m_overlay {

using q4m_xbfp::XB_BLOCK;

#include "qwen4_moe_overlay_configs.hpp"   // FLM_Xclbin/Qwen4/prefill_overlay/host/op_configs.hpp

// must match iron/layout.py
constexpr uint32_t RTP_ADDR = 64768;    // every core's RTP block (checked in the build)
constexpr int RTP_OP = 0, RTP_CALLS = 1, RTP_SWITCHED = 2;
// K_div_k[0] = Din / 512, [1] = rows per core row / 16, [2] = act, [3] = weight format
constexpr int RTP_DQ_K_DIV_K = 4, RTP_DQ_M = 5, RTP_DQ_ACT = 6, RTP_DQ_FMT = 7;
constexpr int DQ_ACT_GLU = 3;            // y = silu(gate) * up: 32 channels per array column
constexpr int DQ_FMT_Q4K = 0, DQ_FMT_Q8 = 1;
constexpr int OP_DQ = 1;
constexpr int OP_DQX = 2;               // dq with x as bfp16 A tiles (qwen4_moe_xbfp.hpp)
constexpr int OP_SX = 3;                // Q8_0 dense products, 128 n per array column (prefill_overlay kernel/sx.h)
constexpr int OP_SX_FRESH = 4;          // array restored to op_sx by launchlib ctrlpkt switch: skip gen_switch, keep RTP_SWITCHED=1
constexpr int RTP_SX_KS = 4, RTP_SX_MG = 5, RTP_SX_ACT = 6;   // 256 k slices, m8 groups per core row and call, 1: silu
constexpr uint32_t OP_LOCK_REG = 0x1F000 + 16 * 15;   // core lock 15 value register
constexpr uint32_t DMA_CTRL_RESET = 0x2;              // bit 1 of a DMA channel control register
constexpr int ROWS = 4, COLS = 8;
constexpr uint32_t UNIT = 4736;          // one weight unit: a Q4_K 32 x 256 block or a padded Q8_0 16 x 256 half block

inline void write_reg(npu_sequence* seq, uint32_t row, uint32_t col, uint32_t offset, uint32_t value) {
    seq->rtp_write(get_tile(row, col), offset, value);
}

inline size_t write_bd(npu_sequence* seq, const reg_block& b) {
    for (size_t i = 0; i < b.words.size(); i++) write_reg(seq, b.row, b.col, b.offset + 4 * (uint32_t)i, b.words[i]);
    return b.words.size();
}

/// @brief the stream switch ports some other op sets and `op` does not (gen_switch disables them)
inline const std::vector<reg_write>& stale_ports(int op) {
    auto build = [](const op_config& mine) {
        auto key = [](const reg_write& w) { return (uint64_t)w.col << 40 | (uint64_t)w.row << 32 | w.offset; };
        std::set<uint64_t> own, seen;
        for (const reg_write& w : mine.sw) own.insert(key(w));
        std::vector<reg_write> out;
        for (const op_config* c : {&op_dq, &op_dqx, &op_sx})
            for (const reg_write& w : c->sw)
                if (!own.count(key(w)) && seen.insert(key(w)).second) out.push_back(w);
        return out;
    };
    static const std::vector<reg_write> dq = build(op_dq), dqx = build(op_dqx), sx = build(op_sx);
    return op == OP_SX ? sx : op == OP_DQX ? dqx : dq;
}

/// @brief configure the array for op (OP_DQ / OP_DQX / OP_SX) from any state (fresh load, another xclbin, a reset):
///        stop every DMA channel, then write the op's stream switches, BDs and lock
///        values, then start its chains
/// @return number of register writes
inline size_t gen_switch(npu_sequence* seq, int op = OP_DQ) {
    const op_config& cfg = op == OP_SX ? op_sx : op == OP_DQX ? op_dqx : op_dq;
    size_t writes = 0;
    // 1. reset every channel: a chain loops forever, waiting on a lock
    for (const reg_write& ch : all_channels) {
        seq->npu_maskwrite(get_tile(ch.row, ch.col), ch.offset, DMA_CTRL_RESET, DMA_CTRL_RESET);
        seq->npu_maskwrite(get_tile(ch.row, ch.col), ch.offset, 0, DMA_CTRL_RESET);
        writes += 2;
    }
    // 2. routes; first off: the ports another op enables and this one leaves alone (a stale circuit
    //    copies a stream to a port nobody drains, and the op stalls)
    for (const reg_write& w : stale_ports(op)) {
        write_reg(seq, w.row, w.col, w.offset, 0);
        writes++;
    }
    for (const reg_write& w : cfg.sw) {
        write_reg(seq, w.row, w.col, w.offset, w.value);
        writes++;
    }
    for (const mask_write& m : cfg.mux) {
        seq->npu_maskwrite(get_tile(m.row, m.col), m.offset, m.value, m.mask);
        writes++;
    }
    // 3. BDs
    for (const reg_block& b : cfg.bds) writes += write_bd(seq, b);
    // 4. lock values, after the reset (a reset chain may hold a lock count).
    //    Not the op lock: every core is waiting on it right now.
    for (const reg_write& w : cfg.locks) {
        if (w.row >= 2 && w.offset == OP_LOCK_REG) continue;
        write_reg(seq, w.row, w.col, w.offset, w.value);
        writes++;
    }
    // 5. start the chains
    for (const chain_start& s : cfg.starts) {
        write_reg(seq, s.row, s.col, s.queue_offset, s.queue_value);
        write_reg(seq, s.row, s.col, s.ctrl_offset, s.ctrl_value);
        writes += 2;
    }
    return writes;
}

/// @brief per-core RTP block for one run of `op`, then let the cores go
/// @param extra (index, value) pairs of the op's own RTP fields
inline void gen_dispatch(npu_sequence* seq, int op, int calls, bool switched, int cols,
                         std::initializer_list<std::pair<int, uint32_t>> extra) {
    for (int r = 0; r < ROWS; r++) {
        for (int c = 0; c < cols; c++) {
            const uint32_t row = r + 2;
            for (const auto& [idx, value] : extra) write_reg(seq, row, c, RTP_ADDR + 4 * idx, value);
            write_reg(seq, row, c, RTP_ADDR + 4 * RTP_OP, op);
            write_reg(seq, row, c, RTP_ADDR + 4 * RTP_CALLS, calls);
            write_reg(seq, row, c, RTP_ADDR + 4 * RTP_SWITCHED, switched ? 1 : 0);
        }
    }
    // after all RTPs: the cores read them as soon as their lock is set
    for (int r = 0; r < ROWS; r++)
        for (int c = 0; c < cols; c++) write_reg(seq, r + 2, c, OP_LOCK_REG, 1);
}

/// @brief the rows per core row of every core (read with a call's first weights)
inline void set_core_m(npu_sequence* seq, uint32_t m) {
    for (int r = 0; r < ROWS; r++)
        for (int c = 0; c < COLS; c++) write_reg(seq, r + 2, c, RTP_ADDR + 4 * RTP_DQ_M, m / 16);
}

// ---- dequant_mm: runtime m (rows per core row) and the fused GLU --------------
// The array works on blocks of 4 core rows x m rows, m a multiple of 16 up to the
// 128 the design is built for. m lives in the cores' RTP (RTP_DQ_M), the shim x / y
// descriptors and the memtile DMA lengths, which the switch loads for m = 128: a
// sequence with another m (or the GLU) re-arms the memtiles and puts them back at
// its end, so the switch's picture of the dq op stays true.
// tools/check_memtile_bds.py checks the ids and values below in every build.
struct rtm_geometry {
    uint32_t blocks;   //!< 4 x m row blocks
    uint32_t m;        //!< rows per core row, multiple of 16
    uint32_t covered;  //!< blocks * 4 * m
};

inline rtm_geometry rtm_pick_geometry(uint32_t rows) {
    assert(rows > 0);
    rtm_geometry g;
    g.blocks = (rows + 511) / 512;
    g.m = 16 * ((rows + g.blocks * 64 - 1) / (g.blocks * 64));
    g.covered = g.blocks * 4 * g.m;
    // a re-arm costs ~50 us; below ~128 rows saved the full blocks are faster
    if (g.blocks * 512 - g.covered < 128) { g.m = 128; g.covered = g.blocks * 512; }
    return g;
}

/// @brief rows a dequant_mm of `rows` rows computes (its x and y must span them)
inline uint32_t dq_rows(uint32_t rows) { return rtm_pick_geometry(rows).covered; }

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

/// @brief put the memtile x / y paths on m rows per core row (m = 128, RTM_Y_RESTORE:
///        back to what the switch loads). Reset the channels, put their locks back
///        (writing the maximum first grants an acquire still pending), rewrite the
///        lengths, start the chains again.
inline void rtm_rearm(npu_sequence* seq, uint32_t m, uint32_t ymode = RTM_Y_PLAIN, bool xbfp = false) {
    auto bd_word = [](uint32_t bd, uint32_t word) { return MT_BD_BASE + MT_BD_STRIDE * bd + 4 * word; };
    const bool glu = ymode == RTM_Y_GLU;
    for (uint32_t col = 0; col < (uint32_t)COLS; col++) {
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
            // words: bf16 x 128 x 512 k / bfp16 x 9 B per 8 k
            for (uint32_t bd : MT_X_S2MM) seq->rtp_write(mt, bd_word(bd, 0), xbfp ? m * 144 : m * 256);
            for (uint32_t bd : MT_X_MM2S) seq->rtp_write(mt, bd_word(bd, 0), xbfp ? m * 72 : m * 128);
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

// ---- where a job's weights are -------------------------------------------------
// An array column computes one group per pass: 64 output rows (the GLU: 32 channels,
// from 32 gate and the 32 matching up rows) over every column block. Its weight stream
// is, per 256-column block, the group's units in the kernel's order (kernel/dq/q4_core.h,
// dequant_mm_bfp16.h): Q4_K 2 units of 32 rows (GLU: gate, up), Q8_0 4 units of 16 rows
// (GLU: gate, gate, up, up).
struct dq_weights {
    int fmt = DQ_FMT_Q4K;
    size_t base = 0;         //!< bytes into the weight buffer (run argument 2)
    /// Q4_K, a routed expert's units (decode: gate_up [h 2][g 8][cb 8][gate, up], down [h 2][g 16][cb 2][2 row
    /// blocks]): group q is gunits contiguous units at base + q gunits UNIT
    uint32_t gunits = 0;
    /// Q8_0, a dense decode round (plan / pack): U 16-row units of the stacked rows, the K columns in S splits of nc
    /// blocks; channel c of 16 at base + c w_ch holds G groups of nb units, [g][cb][b], logical unit
    /// ((c % (16 / S)) G + g) nb + b of split c / (16 / S)
    uint32_t U = 0, S = 1, nc = 0, nb = 0, G = 0;
    size_t w_ch = 0;
    uint32_t reps = 1;       //!< K 256: each split's stream twice (x is zero past column 256)

    /// groups of a job over all rows: 64-row groups, or 32-channel GLU groups
    uint32_t groups(bool glu) const { return fmt == DQ_FMT_Q4K ? 0 : (glu ? U / 4 : (U + 3) / 4); }
};

/// @brief one shim weight DMA (bytes): sizes / strides {iteration, d2, d1, d0} as npu_dma_memcpy_nd takes them
struct w_dma {
    size_t off = 0;
    uint32_t size[4] = {1, 1, 1, 0}, stride[4] = {0, 0, 0, 1};
};

/// @brief a linear weight DMA d as `reps` repeats, each `step` bytes further (a linear BD has no iteration
///        stride: its words go as rows of the largest length the BD wraps)
inline void w_repeat(w_dma& d, uint32_t reps, uint32_t step) {
    const uint32_t words = d.size[3] / 4;
    uint32_t len = std::min<uint32_t>(1024, words / 2);   // at least 2 rows, or the BD is linear again
    while (len > 1 && words % len) len--;
    if (d.size[0] != 1 || d.size[1] != 1 || d.size[2] != 1 || d.size[3] % 4 || len < 1 || words / len > 1024)
        throw std::runtime_error("overlay: a weight DMA that cannot repeat");
    d.size[0] = reps;
    d.size[2] = words / len;
    d.size[3] = 4 * len;
    d.stride[0] = step;
    d.stride[2] = 4 * len;
}

/// @brief the weight DMAs (in stream order, at most 2) of group q
inline int w_group(const dq_weights& w, uint32_t q, bool glu, w_dma out[2]) {
    if (w.fmt == DQ_FMT_Q4K) {
        out[0] = w_dma{};
        out[0].off = w.base + (size_t)q * w.gunits * UNIT;
        out[0].size[3] = w.gunits * UNIT;
        return 1;
    }
    const uint32_t cps = 16 / w.S, per_ch = w.G * w.nb;
    uint32_t u[4];
    for (uint32_t k = 0; k < 4; k++) u[k] = glu ? (k < 2 ? 2 * q + k : w.U / 2 + 2 * q + k - 2) : 4 * q + k;
    if (u[3] >= cps * per_ch) throw std::runtime_error("overlay: a Q8 group past the round's units");
    // unit u's column block 0 of split 0; column block cb is cb nb units further
    size_t a[4];
    for (uint32_t k = 0; k < 4; k++) {
        const uint32_t c0 = u[k] / per_ch, g = u[k] / w.nb % w.G, b = u[k] % w.nb;
        a[k] = w.base + (size_t)c0 * w.w_ch + ((size_t)g * w.nc * w.nb + b) * UNIT;
    }
    // runs of L consecutive units, equally spaced
    int L = 0;
    size_t delta = 0;
    for (int cand : {4, 2, 1}) {
        bool ok = true;
        for (int k = 1; k < 4 && ok; k++)
            if (k % cand) ok = a[k] == a[k - 1] + UNIT;
        const size_t d = cand < 4 ? a[cand] - a[0] : 0;
        for (int k = cand; k < 4 && ok; k += cand) ok = a[k] > a[k - cand] && a[k] - a[k - cand] == d;
        if (ok) { L = cand; delta = d; break; }
    }
    if (!L) throw std::runtime_error("overlay: a Q8 group the shim DMA cannot stream (decode nb " + std::to_string(w.nb) + ")");
    w_dma d;
    if (L == 4 && w.nb == 4) {
        // the column blocks follow each other: one linear stretch
        d.size[3] = w.nc * 4 * UNIT;
    } else {
        // a unit (1184 words) is longer than a wrap (1024): halves; runs; column blocks as the iteration
        d.size[0] = w.nc; d.stride[0] = w.nb * UNIT;
        d.size[1] = 4 / L; d.stride[1] = (uint32_t)delta;
        d.size[2] = 2 * L; d.stride[2] = UNIT / 2;
        d.size[3] = UNIT / 2;
        if (delta / 4 >= (1u << 20)) throw std::runtime_error("overlay: Q8 run stride out of range");
    }
    int n = 0;
    for (uint32_t s = 0; s < w.S; s++)
        for (uint32_t r = 0; r < w.reps; r++) {
            if (n == 2) throw std::runtime_error("overlay: more than 2 weight DMAs per column");
            out[n] = d;
            out[n].off = a[0] + (size_t)s * cps * w.w_ch;
            n++;
        }
    return n;
}

/// @brief one dequant_mm of a batch: y[row .. row + covered][passes of pass_cols] = x[row .. row + covered][Din] W^T,
///        covered = dq_rows(rows) (rows past `rows` are computed on what x holds there and written)
struct dq_job {
    uint32_t row = 0, rows = 0;  //!< x / y rows (x: [row][Din] of argument 1)
    uint32_t groups = 0;         //!< 64-row output groups (GLU: 32-channel), in passes of 8; 0: all of w's
    size_t y_off = 0;            //!< bf16 elements into y (argument 0)
    uint32_t y_pitch = 0;        //!< bf16 elements per y row, >= passes x pass columns
    dq_weights w;
    size_t xb_off = 0;           //!< dqx: bytes into argument 1 of this job's first 16-row block (qwen4_moe_xbfp.hpp)
    uint32_t xb_nb = 0;          //!< dqx: 16-row blocks per k tile of that layout (0: the job's own, dq_rows / 16)
};

/// @brief dequant_mm jobs back to back in one sequence (argument 0 = y, 1 = x, 2 = weights).
///        All share Din (a multiple of 512), the weight format and the activation.
/// @note The cores only count rounds (RTP calls), so the jobs' rounds follow each other, ping-ponging their BDs as
///       within one job. Jobs go by m, largest first: a change of m waits for the rounds in flight, gives the cores
///       the new m (each reads it once its next weights are in) and re-arms the memtiles. Array column c of pass j
///       computes group 8 j + c; a pass's columns past the job's groups read group 0 and write their y to the padding
///       columns (y_pitch).
/// @param configured the op the array is set up for; updated to OP_DQ (OP_DQX)
/// @param xbfp the dqx op: x as bfp16 A tiles at each job's xb_off instead of bf16 rows
/// @param rb, re, ends a slice of the commands (gen_dq_seq_split): only the rounds [rb, re) (with the waits and the
///        re-arms before them), the head when ends & 1, the tail when ends & 2; *rounds: the run's rounds
inline void gen_dq_seq(npu_sequence* seq, int& configured, const std::vector<dq_job>& jobs, uint32_t Din, int fmt, int act,
                       bool xbfp = false, int rb = 0, int re = INT32_MAX, int ends = 3, int* rounds = nullptr) {
    static constexpr npu_tiles IT[8] = {IT0, IT1, IT2, IT3, IT4, IT5, IT6, IT7};
    static constexpr uint32_t desired_k = 512;   // kernel/dq/common.hpp NPU_K_TILE
    const bool glu = act == DQ_ACT_GLU;
    const uint32_t pass_cols = glu ? 256 : 512;  // y columns per pass
    const uint32_t half_cols = pass_cols / 2;    // per memtile group
    const int K_div_k = Din / desired_k;
    if (Din % desired_k || jobs.empty()) throw std::runtime_error("overlay: dequant_mm Din or no jobs");

    std::vector<int> order(jobs.size());
    std::vector<rtm_geometry> geo(jobs.size());
    std::vector<uint32_t> groups(jobs.size());
    int calls = 0;
    for (size_t k = 0; k < jobs.size(); k++) {
        const dq_job& j = jobs[k];
        if (j.w.fmt != fmt || j.rows == 0) throw std::runtime_error("overlay: a dequant_mm job of another format, or empty");
        groups[k] = j.groups ? j.groups : j.w.groups(glu);
        if (!groups[k] || j.y_pitch < (groups[k] + 7) / 8 * pass_cols) throw std::runtime_error("overlay: dequant_mm job y pitch");
        order[k] = (int)k;
        geo[k] = rtm_pick_geometry(j.rows);
        calls += (int)(geo[k].blocks * ((groups[k] + 7) / 8));
    }
    // by m, largest first (stable: equal m keep their order)
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return geo[a].m > geo[b].m; });

    seq->clear_cmds();
    const int op = xbfp ? OP_DQX : OP_DQ;
    const bool switched = configured != op;
    configured = op;
    uint32_t cur_m = geo[order[0]].m;
    if (ends & 1) {
        if (switched) gen_switch(seq, op);
        if (glu) rtm_rearm(seq, cur_m, RTM_Y_GLU, xbfp); else if (cur_m != 128) rtm_rearm(seq, cur_m, RTM_Y_PLAIN, xbfp);
        // every core computes one m x 64 tile per round
        gen_dispatch(seq, op, calls, switched, COLS,
                     {{RTP_DQ_K_DIV_K, (uint32_t)K_div_k}, {RTP_DQ_M, cur_m / 16}, {RTP_DQ_ACT, (uint32_t)act}, {RTP_DQ_FMT, (uint32_t)fmt}});
    }

    // a round's y rows are written when the round after it has been issued: at most
    // two rounds in flight, each BD set (round % 2) reused only once its round is out
    int round = 0, outstanding = 0;
    bool em = true;   // this slice writes the round's commands
    auto wait_round = [&] {
        if (em)
            for (int r = 0; r < 4; r++) {
                seq->npu_dma_wait(IT[r], S2MM, it_channel_0);
                seq->npu_dma_wait(IT[r + 4], S2MM, it_channel_0);
            }
        outstanding--;
    };
    for (int k : order) {
        const dq_job& job = jobs[k];
        const uint32_t m = geo[k].m;
        if (m != cur_m) {
            em = round >= rb && round < re;
            while (outstanding > 0) wait_round();
            if (em) {
                set_core_m(seq, m);
                rtm_rearm(seq, m, glu ? RTM_Y_GLU : RTM_Y_PLAIN, xbfp);
            }
            cur_m = m;
        }
        const uint32_t passes = (groups[k] + 7) / 8;
        // Q4_K groups in whole passes: a block's passes are one task per channel, repeated (the weights a pass
        // further, x again, y a pass's columns further; one token at its end)
        const uint32_t reps = job.w.fmt == DQ_FMT_Q4K && groups[k] % 8 == 0 && passes < 64 ? passes : 1;
        const uint32_t NB = job.xb_nb ? job.xb_nb : geo[k].covered / 16;   // dqx: 16-row blocks per k tile
        if (xbfp && (size_t)NB * XB_BLOCK / 4 >= (1u << 20)) throw std::runtime_error("overlay: dqx job too tall for one x stride");
        for (uint32_t i = 0; i < geo[k].blocks; i++) {
            for (uint32_t j = 0; j < passes; j += reps, round++) {
                em = round >= rb && round < re;
                if (!em) {
                    if (++outstanding == 2) wait_round();
                    continue;
                }
                const int bd_offset = (round % 2) * 8;
                const uint32_t row = job.row + i * m * 4;
                const size_t y_offset = job.y_off + (size_t)row * job.y_pitch + j * pass_cols;
                const size_t x_offset = (size_t)row * Din;
                const npu_bd_id y_bd[2] = {npu_bd_id(0 + bd_offset), npu_bd_id(3 + bd_offset)};
                const npu_bd_id x_bd = npu_bd_id(1 + bd_offset);
                const npu_bd_id w_bd[2][2] = {{npu_bd_id(2 + bd_offset), npu_bd_id(5 + bd_offset)},
                                              {npu_bd_id(4 + bd_offset), npu_bd_id(6 + bd_offset)}};
                for (uint32_t col = 0; col < 4; col++) {
                    for (uint32_t h = 0; h < 2; h++) {
                        const uint32_t c = col + 4 * h, q = 8 * j + c;
                        w_dma d[2];
                        const int n = w_group(job.w, q < groups[k] ? q : 0, glu, d);
                        if (reps > 1) w_repeat(d[0], reps, 8 * job.w.gunits * UNIT);
                        for (int t = 0; t < n; t++)
                            seq->npu_dma_memcpy_nd(sizeof(char), 2, MM2S, IT[c], w_bd[h][t], it_channel_1,
                                {0, 0, 0, (uint32_t)d[t].off},
                                {d[t].size[0], d[t].size[1], d[t].size[2], d[t].size[3]},
                                {d[t].stride[0], d[t].stride[1], d[t].stride[2], d[t].stride[3]}, -1, 0, false, aggressive_cache);
                        seq->npu_dma_memcpy_nd(2, 0, S2MM, IT[c], y_bd[h], it_channel_0,
                            {0, 0, 0, (uint32_t)(y_offset + (size_t)col * m * job.y_pitch + h * half_cols)},
                            {reps, 1, m, half_cols}, {pass_cols, 0, job.y_pitch, 1}, -1, 0, true);
                    }
                    if (xbfp)   // the m rows' blocks of each k tile are one stretch of m / 16 x 9216 B
                        seq->npu_dma_memcpy_nd(sizeof(char), 1, MM2S, IT[2 * col], x_bd, it_channel_0,
                            {0, 0, 0, (uint32_t)(job.xb_off + (size_t)((i * 4 + col) * m / 16) * XB_BLOCK)},
                            {reps, (uint32_t)K_div_k, 9 * m / 16, 1024}, {0, NB * XB_BLOCK, 1024, 1}, -1, 0, false);
                    else
                        seq->npu_dma_memcpy_nd(2, 1, MM2S, IT[2 * col], x_bd, it_channel_0,
                            {0, 0, 0, (uint32_t)(x_offset + (size_t)col * m * Din)},
                            {reps, (uint32_t)K_div_k, m, desired_k}, {0, desired_k, Din, 1}, -1, 0, false);
                }
                if (++outstanding == 2) wait_round();
            }
        }
    }
    if (rounds) *rounds = round;
    em = (ends & 2) != 0;
    while (outstanding > 0) wait_round();
    // leave the switch's configuration behind (the cores get m with every run)
    if (em) {
        if (glu) rtm_rearm(seq, 128, RTM_Y_RESTORE, xbfp); else if (cur_m != 128) rtm_rearm(seq, 128, RTM_Y_PLAIN, xbfp);
    }
    seq->cmds2seq();
}

namespace detail {

// Direct AIE2P TXN word emitters matching npu_sequence's serialization (npu_cmd_write_dma, npu_cmd_ddr,
// npu_cmd_issue_token, npu_cmd_write, npu_cmd_wait): avoids per-op heap allocations for per-layer MoE sequences.
constexpr uint32_t TXN_WRITE = 0;
constexpr uint32_t TXN_BLOCKWRITE = 1;
constexpr uint32_t TXN_MASKWRITE = 3;
constexpr uint32_t TXN_TCT = 0x80;
constexpr uint32_t TXN_DDR_PATCH = 0x81;

inline void append_seq_body(std::vector<uint32_t>& out, uint32_t& ops, npu_sequence& tmp) {
    tmp.cmds2seq();
    const std::pair<uint32_t*, size_t> d = tmp.dump();
    ops += d.first[2];
    if (d.second > 4) out.insert(out.end(), d.first + 4, d.first + d.second);
}

inline void emit_wait(std::vector<uint32_t>& out, uint32_t& ops, npu_tiles tile, dma_direction dir, uint32_t ch) {
    const uint32_t row = ((uint32_t)tile >> 4) & 0xFu;
    const uint32_t col = (uint32_t)tile & 0xFu;
    const uint32_t dv = (dir == MM2S) ? 1u : 0u;
    const uint32_t w[4] = {TXN_TCT, 16u, (row << 8) | (col << 16) | dv, (ch << 24) | 0x10100u};
    out.insert(out.end(), w, w + 4);
    ops++;
}

inline void emit_dma_nd(std::vector<uint32_t>& out, uint32_t& ops, uint32_t elem_size, uint32_t arg_idx, dma_direction dir,
                        npu_tiles tile, npu_bd_id bd_id, uint32_t ch, uint32_t o3, uint32_t s0, uint32_t s1, uint32_t s2,
                        uint32_t s3, uint32_t st0, uint32_t st1, uint32_t st2, uint32_t st3, bool issue_token,
                        cache_flag_t cache_flag = normal_cache) {
    if (dir == S2MM) issue_token = true;
    const uint32_t row = ((uint32_t)tile >> 4) & 0xFu;
    const uint32_t col = (uint32_t)tile & 0xFu;
    const uint32_t bd = (uint32_t)bd_id;
    const uint32_t dv = (dir == MM2S) ? 1u : 0u;
    if (elem_size == 1) {
        s3 >>= 2; o3 >>= 2; st2 >>= 2; st1 >>= 2; st0 >>= 2;
    } else if (elem_size == 2) {
        s3 >>= 1; o3 >>= 1; st2 >>= 1; st1 >>= 1; st0 >>= 1;
    }
    const uint32_t arg_offset = o3 * 4u;
    const bool is_linear = (s1 == 1 && s2 == 1);
    uint32_t d0_sz, d0_st, d1_sz, d1_st, d2_st, it_sz, it_st;
    if (is_linear) {
        d0_sz = 0; d0_st = 1; d1_sz = 0; d1_st = 1; d2_st = 1; it_sz = 1; it_st = 1;
    } else {
        d0_sz = s3;
        d0_st = s3 != 1 ? st3 : 1u;
        d1_sz = s2;
        d1_st = s2 != 1 ? st2 : 1u;
        d2_st = s1 != 1 ? st1 : 1u;
        if (s0 > 1) {
            it_sz = st0 == 0 ? 1u : s0;
            it_st = st0 == 0 ? 1u : st0;
        } else {
            it_sz = 1; it_st = 1;
        }
    }
    const uint32_t cf = (cache_flag == aggressive_cache) ? 0x0eu : (cache_flag == normal_cache ? 0x02u : 0x00u);
    const uint32_t base = (row << 20) | (col << 25);
    const uint32_t bw[12] = {TXN_BLOCKWRITE, 0u, base | (bd << 5) | 0x1D000u, 48u, s3 * s2 * s1, 0u, 0u,
                             (d0_sz << 20) | (d0_st - 1u), 0xc0000000u | (d1_sz << 20) | (d1_st - 1u),
                             (cf << 24) | (d2_st - 1u), ((it_sz - 1u) << 20) | (it_st - 1u), (1u << 25) | (128u << 18)};
    out.insert(out.end(), bw, bw + 12);
    ops++;
    const uint32_t ddr[12] = {TXN_DDR_PATCH, 48u, 0u, 0u, 0u, 0u, base | (bd << 5) | 0x1D004u, 0u, arg_idx, 0u, arg_offset, 0u};
    out.insert(out.end(), ddr, ddr + 12);
    ops++;
    if (issue_token) {
        const uint32_t tok[7] = {TXN_MASKWRITE, 0u, 0x1D200u + ch * 0x08u + 0x10u * dv + base, 0u, 15u << 8, 0x00001f00u, 28u};
        out.insert(out.end(), tok, tok + 7);
        ops++;
    }
    const uint32_t q_reg = (0x1d204u | (dir == MM2S ? 0x10u : 0u)) + (ch == 1 ? 0x8u : 0u);
    const uint32_t q_val = (bd & 0xFu) | (((s0 - 1u) & 0xFFu) << 16) | ((issue_token ? 1u : 0u) << 31);
    const uint32_t pq[6] = {TXN_WRITE, 0u, base + q_reg, 0u, q_val, 24u};
    out.insert(out.end(), pq, pq + 6);
    ops++;
}

}  // namespace detail

/// @brief direct binary TXN writer for gen_dq_seq (same words as gen_dq_seq, single pass, zero per-op allocations)
inline void gen_dq_seq_fast(npu_sequence* seq, int& configured, const std::vector<dq_job>& jobs, uint32_t Din, int fmt, int act,
                            bool xbfp = false) {
    static constexpr npu_tiles IT[8] = {IT0, IT1, IT2, IT3, IT4, IT5, IT6, IT7};
    static constexpr uint32_t desired_k = 512;
    const bool glu = act == DQ_ACT_GLU;
    const uint32_t pass_cols = glu ? 256 : 512;
    const uint32_t half_cols = pass_cols / 2;
    const int K_div_k = Din / desired_k;
    if (Din % desired_k || jobs.empty()) throw std::runtime_error("overlay: dequant_mm Din or no jobs");

    std::vector<int> order(jobs.size());
    std::vector<rtm_geometry> geo(jobs.size());
    std::vector<uint32_t> groups(jobs.size());
    int calls = 0, est_rounds = 0;
    for (size_t k = 0; k < jobs.size(); k++) {
        const dq_job& j = jobs[k];
        if (j.w.fmt != fmt || j.rows == 0) throw std::runtime_error("overlay: a dequant_mm job of another format, or empty");
        groups[k] = j.groups ? j.groups : j.w.groups(glu);
        if (!groups[k] || j.y_pitch < (groups[k] + 7) / 8 * pass_cols) throw std::runtime_error("overlay: dequant_mm job y pitch");
        order[k] = (int)k;
        geo[k] = rtm_pick_geometry(j.rows);
        const uint32_t passes = (groups[k] + 7) / 8;
        calls += (int)(geo[k].blocks * passes);
        const uint32_t reps = j.w.fmt == DQ_FMT_Q4K && groups[k] % 8 == 0 && passes < 64 ? passes : 1;
        est_rounds += (int)(geo[k].blocks * ((passes + reps - 1) / reps));
    }
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return geo[a].m > geo[b].m; });

    static const std::pair<uint32_t, uint32_t> hdr = [] {
        npu_sequence h(device_npu2, false);
        h.cmds2seq();
        const uint32_t* p = h.dump().first;
        return std::make_pair(p[0], p[1]);
    }();
    std::vector<uint32_t> words;
    words.reserve(512 + (size_t)est_rounds * 1024);
    words.push_back(hdr.first);
    words.push_back(hdr.second);
    words.push_back(0);
    words.push_back(0);
    uint32_t ops = 0;

    const int op = xbfp ? OP_DQX : OP_DQ;
    const bool switched = configured != op;
    configured = op;
    uint32_t cur_m = geo[order[0]].m;
    {
        npu_sequence head(device_npu2, false);
        if (switched) gen_switch(&head, op);
        if (glu) rtm_rearm(&head, cur_m, RTM_Y_GLU, xbfp);
        else if (cur_m != 128) rtm_rearm(&head, cur_m, RTM_Y_PLAIN, xbfp);
        gen_dispatch(&head, op, calls, switched, COLS,
                     {{RTP_DQ_K_DIV_K, (uint32_t)K_div_k}, {RTP_DQ_M, cur_m / 16}, {RTP_DQ_ACT, (uint32_t)act}, {RTP_DQ_FMT, (uint32_t)fmt}});
        detail::append_seq_body(words, ops, head);
    }

    int round = 0, outstanding = 0;
    auto wait_round = [&] {
        for (int r = 0; r < 4; r++) {
            detail::emit_wait(words, ops, IT[r], S2MM, it_channel_0);
            detail::emit_wait(words, ops, IT[r + 4], S2MM, it_channel_0);
        }
        outstanding--;
    };
    for (int k : order) {
        const dq_job& job = jobs[k];
        const uint32_t m = geo[k].m;
        if (m != cur_m) {
            while (outstanding > 0) wait_round();
            npu_sequence mid(device_npu2, false);
            set_core_m(&mid, m);
            rtm_rearm(&mid, m, glu ? RTM_Y_GLU : RTM_Y_PLAIN, xbfp);
            detail::append_seq_body(words, ops, mid);
            cur_m = m;
        }
        const uint32_t passes = (groups[k] + 7) / 8;
        const uint32_t reps = job.w.fmt == DQ_FMT_Q4K && groups[k] % 8 == 0 && passes < 64 ? passes : 1;
        const uint32_t NB = job.xb_nb ? job.xb_nb : geo[k].covered / 16;
        if (xbfp && (size_t)NB * XB_BLOCK / 4 >= (1u << 20)) throw std::runtime_error("overlay: dqx job too tall for one x stride");
        for (uint32_t i = 0; i < geo[k].blocks; i++) {
            for (uint32_t j = 0; j < passes; j += reps, round++) {
                const int bd_offset = (round % 2) * 8;
                const uint32_t row = job.row + i * m * 4;
                const size_t y_offset = job.y_off + (size_t)row * job.y_pitch + j * pass_cols;
                const size_t x_offset = (size_t)row * Din;
                const npu_bd_id y_bd[2] = {npu_bd_id(0 + bd_offset), npu_bd_id(3 + bd_offset)};
                const npu_bd_id x_bd = npu_bd_id(1 + bd_offset);
                const npu_bd_id w_bd[2][2] = {{npu_bd_id(2 + bd_offset), npu_bd_id(5 + bd_offset)},
                                              {npu_bd_id(4 + bd_offset), npu_bd_id(6 + bd_offset)}};
                for (uint32_t col = 0; col < 4; col++) {
                    for (uint32_t h = 0; h < 2; h++) {
                        const uint32_t c = col + 4 * h, q = 8 * j + c;
                        w_dma d[2];
                        const int n = w_group(job.w, q < groups[k] ? q : 0, glu, d);
                        if (reps > 1) w_repeat(d[0], reps, 8 * job.w.gunits * UNIT);
                        for (int t = 0; t < n; t++)
                            detail::emit_dma_nd(words, ops, sizeof(char), 2, MM2S, IT[c], w_bd[h][t], it_channel_1,
                                                (uint32_t)d[t].off, d[t].size[0], d[t].size[1], d[t].size[2], d[t].size[3],
                                                d[t].stride[0], d[t].stride[1], d[t].stride[2], d[t].stride[3], false, aggressive_cache);
                        detail::emit_dma_nd(words, ops, 2, 0, S2MM, IT[c], y_bd[h], it_channel_0,
                                            (uint32_t)(y_offset + (size_t)col * m * job.y_pitch + h * half_cols),
                                            reps, 1, m, half_cols, pass_cols, 0, job.y_pitch, 1, true);
                    }
                    if (xbfp)
                        detail::emit_dma_nd(words, ops, sizeof(char), 1, MM2S, IT[2 * col], x_bd, it_channel_0,
                                            (uint32_t)(job.xb_off + (size_t)((i * 4 + col) * m / 16) * XB_BLOCK),
                                            reps, (uint32_t)K_div_k, 9 * m / 16, 1024, 0, NB * XB_BLOCK, 1024, 1, false);
                    else
                        detail::emit_dma_nd(words, ops, 2, 1, MM2S, IT[2 * col], x_bd, it_channel_0,
                                            (uint32_t)(x_offset + (size_t)col * m * Din),
                                            reps, (uint32_t)K_div_k, m, desired_k, 0, desired_k, Din, 1, false);
                }
                if (++outstanding == 2) wait_round();
            }
        }
    }
    while (outstanding > 0) wait_round();
    if (glu || cur_m != 128) {
        npu_sequence tail(device_npu2, false);
        if (glu) rtm_rearm(&tail, 128, RTM_Y_RESTORE, xbfp);
        else rtm_rearm(&tail, 128, RTM_Y_PLAIN, xbfp);
        detail::append_seq_body(words, ops, tail);
    }
    words[2] = ops;
    words[3] = (uint32_t)(words.size() << 2);
    seq->from_vector(words);
}

/// @brief gen_dq_seq written as `parts` slices of its rounds on as many threads, joined into one sequence (the same
///        words: each slice's commands without its 4-word header, the header counting them all)
inline void gen_dq_seq_split(npu_sequence* seq, int& configured, const std::vector<dq_job>& jobs, uint32_t Din, int fmt, int act,
                             int parts, bool xbfp = false) {
    static const bool fast = [] { const char* e = std::getenv("Q4M_SEQ_FAST"); return !e || std::atoi(e) != 0; }();
    if (fast) {
        gen_dq_seq_fast(seq, configured, jobs, Din, fmt, act, xbfp);
        return;
    }
    int rounds = 0;
    {
        int c = configured;
        npu_sequence probe(device_npu2, false);   // counts the rounds; writes only the head
        gen_dq_seq(&probe, c, jobs, Din, fmt, act, xbfp, 0, 0, 0, &rounds);
    }
    if (parts < 2 || rounds < 2 * parts) {
        gen_dq_seq(seq, configured, jobs, Din, fmt, act, xbfp);
        return;
    }
    std::vector<std::unique_ptr<npu_sequence>> part;
    for (int p = 0; p < parts; p++) part.push_back(std::make_unique<npu_sequence>(device_npu2, false));
    std::vector<std::thread> th;
    const int from = configured;
    for (int p = 0; p < parts; p++)
        th.emplace_back([&, p] {
            int c = from;
            const int rb = (int)((int64_t)rounds * p / parts), re = (int)((int64_t)rounds * (p + 1) / parts);
            gen_dq_seq(part[p].get(), c, jobs, Din, fmt, act, xbfp, rb, re, (p == 0 ? 1 : 0) | (p == parts - 1 ? 2 : 0));
        });
    for (std::thread& t : th) t.join();
    configured = xbfp ? OP_DQX : OP_DQ;
    std::vector<uint32_t> words;
    uint32_t count = 0, lines = 4;
    size_t total = 4;
    for (auto& s : part) total += s->dump().second - 4;
    words.reserve(total);
    for (int p = 0; p < parts; p++) {
        const std::pair<uint32_t*, size_t> d = part[p]->dump();
        if (p == 0) words.insert(words.end(), d.first, d.first + 4);
        count += d.first[2];
        lines += (uint32_t)d.second - 4;
        words.insert(words.end(), d.first + 4, d.first + d.second);
    }
    words[2] = count;
    words[3] = lines << 2;
    seq->from_vector(words);
}

// ---- sx: the dense Q8_0 products at 128 n per array column ------------------------
// A call computes 4 core rows x 8 mg rows (one row block of 32 mg rows) x 1024 n (one pass: column c the 8 units
// 64 j + 8 c .. + 7 of pass j, n 16 u + row). Per call and column: the units' ks slices from the weight buffer in
// place (the decode round's layout, nb | 8), the core row's x as [ks][mg] chunks of the sx x layout, the y of
// memtile c (core row c % 4, n half c / 4) as 8 mg rows x 512. A round of S 2 splits (its 8 channels each an S 1
// round over K / 2) runs as twice the passes, split s's partial y at 1024 (s passes + j): the caller adds them.
struct sx_geometry {
    uint32_t blocks;   //!< row blocks (calls per pass)
    uint32_t mg;       //!< m8 groups per core row and call, a multiple of 4 up to 16
    uint32_t covered;  //!< blocks x 32 mg rows
};

inline sx_geometry sx_pick_geometry(uint32_t rows) {
    sx_geometry g;
    g.blocks = (rows + 511) / 512;
    g.mg = 4 * ((rows + g.blocks * 128 - 1) / (g.blocks * 128));
    g.covered = g.blocks * 32 * g.mg;
    return g;
}

/// @brief rows an sx product of `rows` rows computes (its x layout and y must span them)
inline uint32_t sx_rows(uint32_t rows) { return sx_pick_geometry(rows).covered; }

constexpr uint32_t SX_TILE = 72;                   //!< one bfp16 8 x 8 A tile (8 rows x 9 B)
constexpr uint32_t SX_CHUNK = 32 * SX_TILE;        //!< one m8 group x 256 k

inline size_t sx_x_bytes(uint32_t K, uint32_t groups8) { return (size_t)(K / 256) * groups8 * SX_CHUNK; }

/// @brief byte offset of row t, column col (a multiple of 8) in the sx layout [K / 256][groups8][kt 32][r 8][9 B]
inline size_t sx_off(uint32_t groups8, uint32_t t, uint32_t col) {
    return (((size_t)(col >> 8) * groups8 + (t >> 3)) * 32 + ((col & 255) >> 3)) * SX_TILE + (t & 7) * q4m_xbfp::XB_ROW8;
}

struct sx_job {
    uint32_t row = 0, rows = 0;  //!< y rows; x rows of the sx layout (from its group row / 8)
    size_t y_off = 0;            //!< bf16 elements into y (argument 0)
    uint32_t y_pitch = 0;        //!< >= S x passes x 1024
    dq_weights w;                //!< Q8_0, S 1 or 2, nb | 8
    size_t x_off = 0;            //!< bytes into argument 1 of the layout's group 0
    uint32_t x_groups = 0;       //!< m8 groups per k slice of that layout (>= (row + covered) / 8)
};

/// @brief the shim weight DMA of the 8 units from u0 (all k slices)
inline w_dma sx_w_dma(const dq_weights& w, uint32_t u0) {
    const uint32_t per_ch = w.G * w.nb, n = 8 / w.nb;
    auto addr = [&](uint32_t u) {
        return w.base + (size_t)(u / per_ch) * w.w_ch + ((size_t)(u / w.nb % w.G) * w.nc * w.nb + u % w.nb) * UNIT;
    };
    w_dma d;
    d.off = addr(u0);
    const size_t delta = n > 1 ? addr(u0 + w.nb) - addr(u0) : 0;
    for (uint32_t k = 1; k < n; k++)
        if (addr(u0 + k * w.nb) != d.off + k * delta) throw std::runtime_error("overlay: sx units not equally spaced");
    if (delta / 4 >= (1u << 20)) throw std::runtime_error("overlay: sx unit stride out of range");
    d.size[0] = w.nc; d.stride[0] = w.nb * UNIT;
    d.size[1] = n;    d.stride[1] = (uint32_t)delta;
    d.size[2] = 2 * w.nb; d.stride[2] = UNIT / 2;
    d.size[3] = UNIT / 2;
    return d;
}

// The mem tile's unit buffers: two halves (qw0, qw1) of hu units each, every half read `reads` times (once per row
// block: one credit for each of MM2S 2 / 3 per read) before S2MM 5 refills it. The switch loads hu 8, reads 1 (one k
// slice per half, the weights streamed with every call); a pass whose units fit (8 ks <= 64) keeps them for all of
// its row blocks: hu 4 ks, reads = blocks.
constexpr uint32_t MT_SX_QW_S2MM_BD[] = {38, 39}, MT_SX_QW_MM2S_BD[] = {20, 21, 40, 41};
constexpr uint32_t MT_SX_QW_PROD[] = {10, 12}, MT_SX_QW_CONS[] = {11, 13};
constexpr rtm_channel MT_SX_QW_CH[] = {{0xA0628, 38}, {0xA0640, 20}, {0xA0648, 40}};   // S2MM5, MM2S2, MM2S3
constexpr uint32_t SX_HU_MAX = 32;

inline void sx_rearm(npu_sequence* seq, uint32_t hu, uint32_t reads) {
    auto bd_word = [](uint32_t bd, uint32_t word) { return MT_BD_BASE + MT_BD_STRIDE * bd + 4 * word; };
    if (hu < 2 || hu % 2 || hu > SX_HU_MAX || reads < 1 || 2 * reads > 63) throw std::runtime_error("overlay: sx re-arm");
    for (uint32_t col = 0; col < (uint32_t)COLS; col++) {
        const npu_tiles mt = get_tile(1, col);
        for (auto& c : MT_SX_QW_CH) seq->rtp_write(mt, c.ctrl, DMA_CTRL_RESET);
        for (uint32_t i = 0; i < 2; i++) {
            seq->rtp_write(mt, MT_LOCK_BASE + MT_LOCK_STRIDE * MT_SX_QW_PROD[i], 63);
            seq->rtp_write(mt, MT_LOCK_BASE + MT_LOCK_STRIDE * MT_SX_QW_PROD[i], 2 * reads);
            seq->rtp_write(mt, MT_LOCK_BASE + MT_LOCK_STRIDE * MT_SX_QW_CONS[i], 63);
            seq->rtp_write(mt, MT_LOCK_BASE + MT_LOCK_STRIDE * MT_SX_QW_CONS[i], 0);
            // S2MM 5: hu units; acquire 2 reads of prod, release 2 reads to cons (word 7: valid, rel value, rel id,
            // acq enable, acq value, acq id; mem tile lock ids from 64)
            const uint32_t bd = MT_SX_QW_S2MM_BD[i], n = 2 * reads;
            seq->rtp_write(mt, bd_word(bd, 0), hu * (UNIT / 4));
            seq->rtp_write(mt, bd_word(bd, 7), 0x80000000u | (n & 0x7F) << 24 | (64 + MT_SX_QW_CONS[i]) << 16 | 0x8000u
                                                   | ((0u - n) & 0x7F) << 8 | (64 + MT_SX_QW_PROD[i]));
        }
        // MM2S 2 / 3: every other unit of a half (D2 wrap hu / 2, stride 2 units)
        for (uint32_t bd : MT_SX_QW_MM2S_BD) {
            seq->rtp_write(mt, bd_word(bd, 0), hu / 2 * (UNIT / 4));
            seq->rtp_write(mt, bd_word(bd, 4), (hu / 2) << 17 | (2 * UNIT / 4 - 1));
        }
        for (auto& c : MT_SX_QW_CH) { seq->rtp_write(mt, c.ctrl, 0); seq->rtp_write(mt, c.ctrl + 4, c.start_bd); }
    }
}

// The two cores of a pair (core rows 0 | 1, 2 | 3) add a row's k halves in opposite orders, so a row's sum depends on
// the core that computes it. Q4M_SX_IL (default on): a pair's 2 mg groups of a call interleaved, core row 2 p + e taking
// the pair's groups of parity e -- a row's core then follows its own m8 group's parity, the same for every run that
// starts at a multiple of 16 rows (a prefix's resumed tail as in the prompt's single pass); 0: core row r the call's
// mg groups r mg .. (r + 1) mg - 1.
inline bool sx_interleave() {
    static const bool on = [] { const char* e = std::getenv("Q4M_SX_IL"); return !e || std::atoi(e) != 0; }();
    return on;
}

/// @brief one sx product (argument 0 = y, 1 = x in the sx layout, 2 = weights); act 1: silu
/// @param configured the op the array is set up for; updated to OP_SX
inline void gen_sx_seq(npu_sequence* seq, int& configured, const sx_job& job, uint32_t K, int act = 0) {
    static constexpr npu_tiles IT[8] = {IT0, IT1, IT2, IT3, IT4, IT5, IT6, IT7};
    const dq_weights& w = job.w;
    if (w.fmt != DQ_FMT_Q8 || (w.S != 1 && w.S != 2) || 8 % w.nb || K % (256 * w.S) || w.nc != K / w.S / 256 || job.rows == 0)
        throw std::runtime_error("overlay: sx needs Q8_0, S 1 or 2, nb | 8, K a multiple of 256 S");
    const sx_geometry geo = sx_pick_geometry(job.rows);
    // per split: its units, k slices; the splits' passes one after the other
    const uint32_t units = 16 / w.S * w.G * w.nb, passes = (w.U + 63) / 64, ks = K / w.S / 256, mg = geo.mg, vpasses = w.S * passes;
    if (job.y_pitch < vpasses * 1024) throw std::runtime_error("overlay: sx y pitch");
    if (job.row % 8 || (job.row + geo.covered) / 8 > job.x_groups) throw std::runtime_error("overlay: sx x layout too short");
    if ((size_t)job.x_groups * SX_CHUNK / 4 >= (1u << 20)) throw std::runtime_error("overlay: sx x slice stride out of range");

    seq->clear_cmds();
    const bool switched = configured != OP_SX;
    if (switched && configured != OP_SX_FRESH) gen_switch(seq, OP_SX);
    configured = OP_SX;
    // the pass's units kept in the mem tile for all its row blocks, if they fit
    const bool keep = geo.blocks > 1 && 4 * ks <= SX_HU_MAX;
    if (keep) sx_rearm(seq, 4 * ks, geo.blocks);
    gen_dispatch(seq, OP_SX, (int)(geo.blocks * vpasses), switched, COLS,
                 {{RTP_SX_KS, ks}, {RTP_SX_MG, mg}, {RTP_SX_ACT, (uint32_t)act}});

    // core row r's i-th m8 group of a call (from row0 / 8): interleaved 2 (r / 2) mg + 2 i + r % 2 (needs row0 / 8 even:
    // the job's row a multiple of 16), else r mg + i
    const bool il = sx_interleave() && job.row % 16 == 0;
    const uint32_t g_step = il ? 2 : 1;
    auto g_first = [&](uint32_t r) { return il ? 2 * (r / 2) * mg + r % 2 : r * mg; };
    int call = 0, outstanding = 0;
    auto wait_call = [&] {
        for (int c = 0; c < COLS; c++) seq->npu_dma_wait(IT[c], S2MM, it_channel_0);
        outstanding--;
    };
    for (uint32_t jj = 0; jj < vpasses; jj++)
        for (uint32_t b = 0; b < geo.blocks; b++, call++) {
            const uint32_t s = jj / passes, j = jj % passes;
            dq_weights ws = w;   // split s: an S 1 round of 16 / S channels
            ws.base = w.base + (size_t)s * (16 / w.S) * w.w_ch;
            const size_t x_off = job.x_off + (size_t)s * ks * job.x_groups * SX_CHUNK;
            const int o = (call % 2) * 8;
            const uint32_t row0 = job.row + b * 32 * mg;
            for (uint32_t c = 0; c < (uint32_t)COLS; c++) {
                // columns past the round's units read the first ones; their y lands in the pitch's padding
                const uint32_t u0 = 64 * j + 8 * c;
                const w_dma d = sx_w_dma(ws, u0 + 8 <= units ? u0 : 0);
                if (b == 0 || !keep) seq->npu_dma_memcpy_nd(sizeof(char), 2, MM2S, IT[c], npu_bd_id(1 + o), it_channel_1,
                    {0, 0, 0, (uint32_t)d.off}, {d.size[0], d.size[1], d.size[2], d.size[3]},
                    {d.stride[0], d.stride[1], d.stride[2], d.stride[3]}, -1, 0, false, aggressive_cache);
                const uint32_t r = c % 4, h = c / 4;
                seq->npu_dma_memcpy_nd(2, 0, S2MM, IT[c], npu_bd_id(0 + o), it_channel_0,
                    {0, 0, 0, (uint32_t)(job.y_off + (size_t)(row0 + 8 * g_first(r)) * job.y_pitch + 1024 * jj + 512 * h)},
                    il ? std::vector<uint32_t>{1, mg, 8, 512} : std::vector<uint32_t>{1, 1, 8 * mg, 512},
                    il ? std::vector<uint32_t>{0, 16 * job.y_pitch, job.y_pitch, 1} : std::vector<uint32_t>{0, 0, job.y_pitch, 1},
                    -1, 0, true);
            }
            // core row r's x: memtile 2 r
            for (uint32_t r = 0; r < (uint32_t)ROWS; r++)
                seq->npu_dma_memcpy_nd(sizeof(char), 1, MM2S, IT[2 * r], npu_bd_id(2 + o), it_channel_0,
                    {0, 0, 0, (uint32_t)(x_off + (size_t)(row0 / 8 + g_first(r)) * SX_CHUNK)},
                    {1, ks, mg, SX_CHUNK}, {0, job.x_groups * SX_CHUNK, g_step * SX_CHUNK, 1}, -1, 0, false);
            if (++outstanding == 2) wait_call();
        }
    while (outstanding > 0) wait_call();
    if (keep) sx_rearm(seq, 8, 1);
    seq->cmds2seq();
}

/// @brief register writes of one switch (for reporting)
inline size_t switch_writes() {
    npu_sequence scratch(device_npu2, false);
    return gen_switch(&scratch);
}

} // namespace q4m_overlay
