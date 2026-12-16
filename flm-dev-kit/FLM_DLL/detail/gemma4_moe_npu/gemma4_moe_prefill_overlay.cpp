// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file gemma4_moe_prefill_overlay.cpp
/// \brief The prefill overlay: switching the array between its ops, and the dequant_mm runs
/// \note gen_switch / gen_dispatch / rtm_rearm / glu_gather_dma are the ones the
///       overlay's own test checks bit for bit against the standalone xclbins
///       (FLM_Xclbin/Gemma4_26B_A4B/prefill_overlay/host/overlay_host.hpp).
#include <algorithm>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <immintrin.h>
#include <iostream>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>
#include "gemma4_moe_prefill_overlay.hpp"
#include "gemma4_moe_prefill_ops.hpp"
#include "gemma4_moe_kv_bfp16.hpp"
#include "weight_desc.hpp"
#if !defined(FLM_USE_HRX)
#include <algorithm>
#include "launch/txn/elf.hpp"
#endif

// Each op's configuration (routes, BDs, lock values, chain starts), generated from
// the overlay build by FLM_Xclbin/Gemma4_26B_A4B/prefill_overlay/tools/extract_txn2.py
// (its host/op_configs.hpp). Copy it again whenever the overlay is rebuilt.
namespace gemma4_overlay_cfg {
#include "gemma4_moe_overlay_configs.hpp"
}

namespace {
using namespace gemma4_overlay_cfg;
using overlay_t = gemma4_moe_prefill_overlay;

// must match the overlay's iron/layout.py
constexpr uint32_t RTP_ADDR = 64768;                   // every core's RTP block
constexpr int RTP_OP = 0, RTP_CALLS = 1, RTP_SWITCHED = 2;
// K_div_k[0] = Din / 256, K_div_k[1] = rows per core row / 16: two consecutive words
constexpr int RTP_DQ_K_DIV_K = 4, RTP_DQ_M = 5, RTP_DQ_ACT = 6;
constexpr uint32_t DQ_ACT_GELU_GLU = 4;                // y = gelu_tanh(gate) * up of the core's two n slices
constexpr int RTP_AT_L_BEGIN = 8, RTP_AT_L_CHUNKS = 9, RTP_AT_WINDOW = 10;
constexpr uint32_t OP_LOCK_REG = 0x1F000 + 16 * 15;    // core lock 15 value register
constexpr uint32_t DMA_CTRL_RESET = 0x2;               // bit 1 of a DMA channel control register
constexpr int ROWS = 4, DQ_COLS = 8, ATTN_COLS = 8;

/// \brief run.wait(), keeping the host's flush marks made while the run was in flight
/// \note On HRX a sync_to_device() only marks the buffer (host_dirty); the next run that binds it
///       flushes it. run::wait() then clears that mark on every buffer the run binds, also one the
///       host set after the run was recorded: the rows it wrote meanwhile for the next run (q roped in
///       place, the next attention part's K/V tiles, o's bfp16 x) would never be flushed, and the
///       next run would read memory the host cache had not written back. A mark present at the wait
///       is one set since the record (which flushed and cleared the run's marks), so it is put back.
ert_cmd_state wait_keeping_host_marks(flm_rt::run& run) {
#if defined(FLM_USE_HRX)
    std::vector<std::pair<hrx_buffer_t, hrx::BufCoh>> kept;
    {
        std::lock_guard<std::mutex> lk(hrx::buf_coh_mu());
        auto& coh = hrx::buf_coh();
        for (const hrx_buffer_ref_t& b : run.binds_) {
            const auto it = b.buffer ? coh.find(b.buffer) : coh.end();
            if (it != coh.end() && it->second.host_dirty) kept.emplace_back(b.buffer, it->second);
        }
    }
    const ert_cmd_state state = run.wait();
    if (!kept.empty()) {
        std::lock_guard<std::mutex> lk(hrx::buf_coh_mu());
        auto& coh = hrx::buf_coh();
        for (const auto& [buffer, marks] : kept) {   // merged with a mark another thread made since
            hrx::BufCoh& c = coh[buffer];
            if (!c.host_dirty) {
                c.host_dirty = true;
                c.host_all = marks.host_all;
                c.host_ranges = marks.host_ranges;
            } else if (!c.host_all) {
                if (marks.host_all) {
                    c.host_all = true;
                    c.host_ranges.clear();
                } else {
                    for (const auto& r : marks.host_ranges) hrx::coh_add_range(c.host_ranges, r.first, r.second);
                }
            }
        }
    }
    return state;
#else
    return run.wait();
#endif
}

/// \brief lap(acc): adds the time since the last lap (or reset) to acc
struct stopwatch {
    std::chrono::steady_clock::time_point t = std::chrono::steady_clock::now();
    void reset() { t = std::chrono::steady_clock::now(); }
    void lap(double& acc) {
        const auto now = std::chrono::steady_clock::now();
        acc += std::chrono::duration<double, std::micro>(now - t).count();
        t = now;
    }
};

/// \brief L rows of `bytes` each from src (row stride lds elements) to dst (ldd)
void copy_rows(bf16* dst, size_t ldd, const bf16* src, size_t lds, int L, size_t bytes) {
    gemma4_moe_cpu::for_rows(0, L, [&](int l) { memcpy(dst + (size_t)l * ldd, src + (size_t)l * lds, bytes); });
}

template <typename Seq>   // npu_sequence or dq_seq_writer
void write_reg(Seq* seq, uint32_t row, uint32_t col, uint32_t offset, uint32_t value) {
    seq->rtp_write(get_tile(row, col), offset, value);   // a plain register write
}

const op_config& config_of(int op) {
    return op == overlay_t::OP_DQ ? op_dq : op == overlay_t::OP_ATTN ? op_attn : op_attn_g;
}

using reg_key = std::tuple<uint32_t, uint32_t, uint32_t>;

/// \brief (col, row, offset) of every register of one kind that any op writes
template <typename Get>
std::vector<reg_key> union_of(Get get) {
    std::set<reg_key> all;
    for (const op_config* cfg : {&op_dq, &op_attn, &op_attn_g})
        for (const reg_write& w : get(*cfg)) all.insert({w.col, w.row, w.offset});
    return {all.begin(), all.end()};
}

/// \brief the value `regs` gives (col, row, offset), 0 if it doesn't write it
uint32_t value_in(const std::vector<reg_write>& regs, const reg_key& key) {
    for (const reg_write& w : regs)
        if (w.col == std::get<0>(key) && w.row == std::get<1>(key) && w.offset == std::get<2>(key)) return w.value;
    return 0;
}

template <typename Seq>   // npu_sequence or dq_seq_writer
size_t write_bd(Seq* seq, const reg_block& b) {
    for (size_t i = 0; i < b.words.size(); i++) write_reg(seq, b.row, b.col, b.offset + 4 * (uint32_t)i, b.words[i]);
    return b.words.size();
}

/// \brief configure the array for op `to`, coming from op `from` (OP_NONE: unknown,
///        so everything is written): stop the DMA channels, then write the op's
///        stream switches, BDs and lock values, then start its chains
template <typename Seq>   // npu_sequence or dq_seq_writer
void gen_switch(Seq* seq, int to, int from) {
    static const std::vector<reg_key> sw_regs = union_of([](const op_config& c) -> const auto& { return c.sw; });
    static const std::vector<reg_key> lock_regs = union_of([](const op_config& c) -> const auto& { return c.locks; });
    const op_config& cfg = config_of(to);
    const bool full = from == overlay_t::OP_NONE;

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
    // 2. routes: the op's value, 0 (port off) where only other ops route;
    //    after a known op only the registers whose value differs
    for (const reg_key& key : sw_regs) {
        const uint32_t v = value_in(cfg.sw, key);
        if (!full && v == value_in(config_of(from).sw, key)) continue;
        write_reg(seq, std::get<1>(key), std::get<0>(key), std::get<2>(key), v);
    }
    for (const mask_write& m : cfg.mux) seq->npu_maskwrite(get_tile(m.row, m.col), m.offset, m.value, m.mask);
    // 3. BDs only one op uses stay loaded once written (full switch); the few
    //    more than one op uses are this op's again after every switch
    if (full) {
        for (const op_config* c : {&op_dq, &op_attn, &op_attn_g})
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
template <typename Seq>   // npu_sequence or dq_seq_writer
void gen_dispatch(Seq* seq, int op, int calls, bool switched, int cols,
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
constexpr uint32_t MT_X_MM2S[] = {2, 3};
constexpr uint32_t MT_Y_S2MM[] = {6, 7, 8, 9, 24, 25, 26, 27};
constexpr uint32_t MT_Y_MM2S[] = {28, 29};
constexpr uint32_t MT_X_LOCKS[] = {0, 1, 2, 3, 4}, MT_X_LOCK_INIT[] = {2, 0, 0, 0, 0};
constexpr uint32_t MT_Y_LOCKS[] = {5, 6, 7, 8},    MT_Y_LOCK_INIT[] = {4, 4, 0, 0};
// GLU: a core sends 32 columns per row instead of 64 (y S2MM D2 wrap 8 -> 4 tiles,
// y MM2S D0 wrap 32 -> 16 words, lengths halve)
// RTM_Y_GLU_XB: the GLU output as bfp16 A tiles (DQ_ACT_YB): a core sends m / 8 chunks of 4
// tiles x 72 B (8 rows x 8 channels each), which its region keeps as [m / 16 groups][4 tiles]
// [2 m8 halves][72 B]; the MM2S reads a group's 4 regions in turn: [32 channels = 4 regions x
// 4 tiles = 16 k8][16 rows][9 B], half of an XB 16-row tile (xb_y_dma). RTM_Y_RESTORE_XB puts
// back every dimension word too.
enum rtm_y_mode : uint32_t { RTM_Y_PLAIN = 0, RTM_Y_GLU = 1, RTM_Y_RESTORE = 2, RTM_Y_GLU_XB = 3, RTM_Y_RESTORE_XB = 4 };
constexpr uint32_t MT_Y_S2MM_D2_PLAIN = (8u << 17) | 3u, MT_Y_S2MM_D2_GLU = (4u << 17) | 3u;   // word 4
constexpr uint32_t MT_Y_MM2S_D0_PLAIN = 32u << 17,       MT_Y_MM2S_D0_GLU = 16u << 17;          // word 2
constexpr uint32_t MT_Y_S2MM_XB[4] = {18u << 17, (4u << 17) | 35u, (2u << 17) | 17u, 143u};   // words 2-5
constexpr uint32_t DQ_ACT_YB = 0x200;   // RTP act bit (dequant_mm_bfp16.h)

// XB (x as bfp16 A tiles, see xb_x_dma): the memtile x BDs move m / 16 groups of 4608 B
// per k slice as they come (no re-tiling: dims off); RTM_X_BF16 puts the switch's back
enum rtm_x_mode : uint32_t { RTM_X_KEEP = 0, RTM_X_XB = 1, RTM_X_BF16 = 2 };
const std::vector<uint32_t>& dq_bd_words(uint32_t col, uint32_t row, uint32_t offset) {
    for (const reg_block& b : op_dq.bds)
        if (b.row == row && b.col == col && b.offset == offset) return b.words;
    throw std::logic_error("gemma4_moe_prefill_overlay: no dq BD there");
}

/// \brief put the memtile x / y paths on m rows per core row (m = 128, RTM_Y_RESTORE:
///        back to what the switch loads). Reset the channels, put their locks back
///        (writing the maximum first grants an acquire still pending), rewrite the
///        lengths, start the chains again. One x slab is m rows x 256 columns.
template <typename Seq>   // npu_sequence or dq_seq_writer
void rtm_rearm(Seq* seq, uint32_t m, uint32_t ymode, uint32_t xmode = RTM_X_KEEP) {
    auto bd_word = [](uint32_t bd, uint32_t word) { return MT_BD_BASE + MT_BD_STRIDE * bd + 4 * word; };
    const bool glu = ymode == RTM_Y_GLU, yxb = ymode == RTM_Y_GLU_XB;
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
        // the BDs: the switch's words but those the mode sets (any other mode's are put back).
        // A writer that merges writes gets whole BDs, in BD order: a few BlockWrites per
        // memtile; another the words that may differ (mask) only.
        auto bd = [&](uint32_t id) {
            const std::vector<uint32_t>& sw = dq_bd_words(col, 1, bd_word(id, 0));
            assert(sw.size() == 8);
            std::array<uint32_t, 8> w;
            std::copy(sw.begin(), sw.end(), w.begin());
            return w;
        };
        auto put = [&](uint32_t id, const std::array<uint32_t, 8>& w, uint32_t mask) {
            if constexpr (requires { Seq::merges_writes; }) mask = 0xFF;
            for (uint32_t k = 0; k < 8; k++)
                if (mask >> k & 1) seq->rtp_write(mt, bd_word(id, k), w[k]);
        };
        if (has_x)
            for (uint32_t id : {MT_X_S2MM[0], MT_X_S2MM[1], MT_X_MM2S[0], MT_X_MM2S[1]}) {
                std::array<uint32_t, 8> w = bd(id);   // RTM_X_KEEP: bf16 x, as RTM_X_BF16
                w[0] = xmode == RTM_X_XB ? m * 72 : m * 128;
                if (xmode == RTM_X_XB) w[2] = w[3] = w[4] = w[5] = 0;
                put(id, w, xmode == RTM_X_KEEP ? 0x01 : 0xFF);
            }
        for (uint32_t id : MT_Y_S2MM) {
            std::array<uint32_t, 8> w = bd(id);
            if (yxb) {
                w[0] = m * 9;
                for (uint32_t k = 2; k <= 5; k++) w[k] = MT_Y_S2MM_XB[k - 2];
            } else if (ymode == RTM_Y_RESTORE_XB) {
                w[0] = m * 32;
            } else {
                w[0] = glu ? m * 16 : m * 32;
                if (ymode != RTM_Y_PLAIN) w[4] = glu ? MT_Y_S2MM_D2_GLU : MT_Y_S2MM_D2_PLAIN;
            }
            put(id, w, yxb || ymode == RTM_Y_RESTORE_XB ? 0x3D : ymode != RTM_Y_PLAIN ? 0x11 : 0x01);
        }
        for (uint32_t id : MT_Y_MM2S) {
            std::array<uint32_t, 8> w = bd(id);
            if (yxb) {
                w[0] = m * 36;
                w[2] = 144u << 17;
                w[4] = ((m / 16) << 17) | 143u;
            } else {
                w[0] = glu ? m * 64 : m * 128;
                if (glu || ymode == RTM_Y_RESTORE) w[2] = glu ? MT_Y_MM2S_D0_GLU : MT_Y_MM2S_D0_PLAIN;
                w[4] = (m << 17) | 0x1F;
            }
            put(id, w, ymode != RTM_Y_PLAIN ? 0x15 : 0x11);
        }
        if (has_x) for (auto& c : MT_X_CH) { seq->rtp_write(mt, c.ctrl, 0); seq->rtp_write(mt, c.ctrl + 4, c.start_bd); }
        for (auto& c : MT_Y_CH) { seq->rtp_write(mt, c.ctrl, 0); seq->rtp_write(mt, c.ctrl + 4, c.start_bd); }
    }
}

/// \brief every dq core's rows per core row (between two jobs of one run: the cores
///        are parked on the next job's first weights, and read it once they are in)
template <typename Seq>   // npu_sequence or dq_seq_writer
void set_core_m(Seq* seq, uint32_t m) {
    for (int r = 0; r < ROWS; r++)
        for (int c = 0; c < DQ_COLS; c++) write_reg(seq, r + 2, c, RTP_ADDR + 4 * RTP_DQ_M, m / 16);
}

// ---- XB: x as bfp16 A tiles, converted on the host (overlay_t::to_xb) -------------
// The core reads a 4608 B group (16 rows x 256 k, convert_x_chunk's output) in place
// from its DMA buffer: its x S2MM chain then fills two 4608 B buffers from XB_X_BELOW
// bytes under x0 (the top of the core's stack, which the dq call chain stays below) to
// y_acc instead of the switch's two bf16 slabs. The parity of the buffer a call starts on goes from
// call to call in RTP word 12 (zeroed with each dispatch).
constexpr uint32_t DQ_ACT_XB = 0x100;                  // RTP act bit
constexpr int RTP_DQ_XB_PAR = 12;
constexpr uint32_t XB_GROUP_BYTES = 4608;
constexpr uint32_t XB_X_BELOW = 2 * XB_GROUP_BYTES - 8192;   // dequant_mm_bfp16.h
constexpr uint32_t CORE_X_BD[2] = {0x1D000, 0x1D020}, CORE_X_CTRL = 0x1DE00;
constexpr uint32_t CORE_X_LOCK_PROD = 0x1F000, CORE_X_LOCK_CONS = 0x1F010, CORE_X_LOCK_INIT = 2;

/// \brief every dq core's x chain on the XB buffers (xb) or back to the switch's; only
///        while the cores are parked between runs (the channel idle)
template <typename Seq>   // npu_sequence or dq_seq_writer
void xb_core_x(Seq* seq, bool xb) {
    for (uint32_t col = 0; col < (uint32_t)DQ_COLS; col++)
        for (uint32_t row = 2; row < 2 + (uint32_t)ROWS; row++) {
            const chain_start* st = nullptr;
            for (const chain_start& c : op_dq.starts)
                if (c.row == row && c.col == col && c.ctrl_offset == CORE_X_CTRL) st = &c;
            if (!st) throw std::logic_error("gemma4_moe_prefill_overlay: no dq core x chain");
            const npu_tiles t = get_tile(row, col);
            seq->rtp_write(t, CORE_X_CTRL, DMA_CTRL_RESET);
            seq->rtp_write(t, CORE_X_CTRL, 0);
            const uint32_t x0 = dq_bd_words(col, row, CORE_X_BD[0])[0] >> 14;
            if (x0 < XB_X_BELOW / 4) throw std::logic_error("gemma4_moe_prefill_overlay: dq core x0 below the XB buffers");
            const uint32_t base = x0 - XB_X_BELOW / 4;
            for (uint32_t i = 0; i < 2; i++) {
                std::vector<uint32_t> w = dq_bd_words(col, row, CORE_X_BD[i]);
                if (xb) {
                    w[0] = ((base + i * XB_GROUP_BYTES / 4) << 14) | (XB_GROUP_BYTES / 4);
                    w[2] = w[3] = 0;
                }
                for (uint32_t k = 0; k < 4; k++) seq->rtp_write(t, CORE_X_BD[i] + 4 * k, w[k]);
            }
            seq->rtp_write(t, CORE_X_LOCK_PROD, CORE_X_LOCK_INIT);
            seq->rtp_write(t, CORE_X_LOCK_CONS, 0);
            seq->rtp_write(t, st->queue_offset, st->queue_value);
            seq->rtp_write(t, CORE_X_CTRL, st->ctrl_value);
        }
}

/// \brief every dq core's y chain (MM2S0: a BD pair from its start BD, the switch's 128
///        words each) on 72 words (yxb: a GLU chunk as 4 bfp16 tiles) or back; only while
///        the cores are parked between runs (the channel idle, both y buffers free)
constexpr uint32_t CORE_Y_CTRL = 0x1DE10, CORE_Y_LOCK_PROD = 0x1F040, CORE_Y_LOCK_CONS = 0x1F050, CORE_Y_LOCK_INIT = 2;
constexpr uint32_t CORE_BD_BASE = 0x1D000, CORE_BD_STRIDE = 0x20;
template <typename Seq>   // npu_sequence or dq_seq_writer
void xb_core_y(Seq* seq, bool yxb) {
    for (uint32_t col = 0; col < (uint32_t)DQ_COLS; col++)
        for (uint32_t row = 2; row < 2 + (uint32_t)ROWS; row++) {
            const chain_start* st = nullptr;
            for (const chain_start& c : op_dq.starts)
                if (c.row == row && c.col == col && c.ctrl_offset == CORE_Y_CTRL) st = &c;
            if (!st) throw std::logic_error("gemma4_moe_prefill_overlay: no dq core y chain");
            const npu_tiles t = get_tile(row, col);
            seq->rtp_write(t, CORE_Y_CTRL, DMA_CTRL_RESET);
            seq->rtp_write(t, CORE_Y_CTRL, 0);
            const uint32_t first = st->queue_value & 0xF;
            for (uint32_t bd : {first, first + 1}) {
                const uint32_t w0 = dq_bd_words(col, row, CORE_BD_BASE + CORE_BD_STRIDE * bd)[0];
                if ((w0 & 0x3FFF) != 128) throw std::logic_error("gemma4_moe_prefill_overlay: dq core y BD not as expected");
                seq->rtp_write(t, CORE_BD_BASE + CORE_BD_STRIDE * bd, yxb ? (w0 & ~0x3FFFu) | 72u : w0);
            }
            seq->rtp_write(t, CORE_Y_LOCK_PROD, CORE_Y_LOCK_INIT);
            seq->rtp_write(t, CORE_Y_LOCK_CONS, 0);
            seq->rtp_write(t, st->queue_offset, st->queue_value);
            seq->rtp_write(t, CORE_Y_CTRL, st->ctrl_value);
        }
}

/// \brief shim DMA of one core pair's GLU weights: [up block | gate block] per column
///        block, the up rows' first block at `up` and the gate rows' at `gate` (bytes
///        into the weight buffer), both in the `pairs` order (row block rb's column
///        block cb at (rb / 2) 2 bpr + 2 cb + rb % 2). A Q4_K block (1184 words) is
///        longer than a DMA wrap (1024), so each moves as two halves; the column
///        blocks are the iteration.
template <typename Seq>   // npu_sequence or dq_seq_writer
void glu_gather_dma(Seq* seq, npu_tiles tile, npu_bd_id bd, size_t up, size_t gate, uint32_t Din) {
    const size_t bb = get_quantization_byte_size((size_t)QXNX_ROW_BLOCK_SIZE * QXNX_COL_BLOCK_SIZE, flm_q4k);
    const uint32_t bpr = Din / QXNX_COL_BLOCK_SIZE;
    assert(bpr < 64 && bb % 8 == 0 && gate > up);
    seq->npu_dma_memcpy_nd(sizeof(char), 2, MM2S, tile, bd, it_channel_1,
        {0, 0, 0, (uint32_t)up},
        {bpr, 2, 2, (uint32_t)(bb / 2)},
        {(uint32_t)(2 * bb), (uint32_t)(gate - up), (uint32_t)(bb / 2), 1}, -1, 0, false, aggressive_cache);
}

/// \brief the rows per core row (m) and 4 x m row blocks a dequant_mm of `rows` rows runs
///        with: the fewest blocks of at most 512 rows, m as small as covers them. A re-arm
///        costs ~50 us (~20 us in a batched run: its writer merges the BD writes), so
///        below ~128 rows saved the plain m = 128 blocks are faster.
/// \param xb the XB geometry (XB_M_MAX)
overlay_t::dq_geometry pick_geometry(uint32_t rows, bool xb = false) {
    assert(rows > 0);
    const uint32_t m_max = xb ? overlay_t::XB_M_MAX : 128, rows_max = 4 * m_max;
    overlay_t::dq_geometry g;
    g.blocks = (rows + rows_max - 1) / rows_max;
    g.m = 16 * ((rows + g.blocks * 64 - 1) / (g.blocks * 64));
    g.covered = g.blocks * 4 * g.m;
    if (g.blocks * rows_max - g.covered < m_max) { g.m = m_max; g.covered = g.blocks * rows_max; }
    return g;
}

/// \brief dequant_mm runs back to back in one sequence: for each job,
///        y[row .. row + covered][Dy] = x[row .. row + covered][Din] W^T, W Q4_K (relaid
///        blocks) at the job's w_offset, covered = dq_rows(rows). Buffers: arg 0 = y,
///        1 = x, 2 = the weight buffer. One job is the plain single run.
/// \note gen_dq_run of FLM_Xclbin/Gemma4_26B_A4B/prefill_overlay/host/overlay_host.hpp
///       with many jobs. Core column c of 8 takes 64 output rows (32 GLU channels); the
///       4 cores of a column split the 4 m rows of a block. The cores only count rounds
///       (RTP calls), so the jobs' rounds follow each other, ping-ponging their BDs as
///       within one job. Jobs go by m, largest first: a change of m waits for the rounds
///       in flight, gives the cores the new m (each reads it once its next weights are
///       in) and re-arms the memtiles.
/// \note A job's channel_bytes 0: the rows run straight through the buffer (`pairs`,
///       what the attention / dense weights use). Otherwise a routed expert's
///       `expert_channels` view: its 64-row chunks alternate between two streams this
///       far apart, so 64 output rows come from one stream (see w_chunk below).
/// \param glu the fused GLU (act 4): y = gelu_tanh(gate) * up, Dy = Dout / 2; W's up and
///        gate rows interleave in pieces of each job's glu_piece rows
/// \param xb DQ_XB_ROWS: pick_geometry's XB geometry; DQ_XB_X: also x in the XB layout
///        (overlay_t::to_xb), each job's rows at byte row * Din * 9 / 8 of the x buffer
template <typename Seq>   // npu_sequence or dq_seq_writer
void gen_dq_seq(Seq* seq, int from, const std::vector<overlay_t::dq_job>& jobs,
                uint32_t Din, uint32_t Dout, bool glu, unsigned xb = 0) {
    static constexpr npu_tiles IT[8] = {IT0, IT1, IT2, IT3, IT4, IT5, IT6, IT7};
    static constexpr uint32_t desired_k = 256;   // kernel/dq/common.hpp NPU_K_TILE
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
    std::vector<overlay_t::dq_geometry> geo(jobs.size());
    int calls = 0;
    for (size_t k = 0; k < jobs.size(); k++) {
        order[k] = (int)k;
        geo[k] = pick_geometry((uint32_t)jobs[k].rows, xb != 0);
        calls += (int)geo[k].blocks * N_div_n;
    }
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return geo[a].m > geo[b].m; });

    seq->clear_cmds();
    const bool switched = from != overlay_t::OP_DQ;
    if (switched) gen_switch(seq, overlay_t::OP_DQ, from);
    const bool xb_x = (xb & overlay_t::DQ_XB_X) == overlay_t::DQ_XB_X;
    const bool xb_y = glu && (xb & overlay_t::DQ_XB_Y) == overlay_t::DQ_XB_Y;
    assert(!xb_y || Dy % (2 * half_cols) == 0);   // a round's channels: one k slice of y
    const uint32_t xmode = xb_x ? RTM_X_XB : RTM_X_KEEP, glu_mode = xb_y ? RTM_Y_GLU_XB : RTM_Y_GLU;
    uint32_t cur_m = geo[order[0]].m;
    if (xb_x) xb_core_x(seq, true);
    if (xb_y) xb_core_y(seq, true);
    if (glu) rtm_rearm(seq, cur_m, glu_mode, xmode);
    else if (cur_m != 128 || xb_x) rtm_rearm(seq, cur_m, RTM_Y_PLAIN, xmode);
    // every core computes one m x 64 tile per round
    if (xb_x)
        gen_dispatch(seq, overlay_t::OP_DQ, calls, switched, DQ_COLS,
                     {{RTP_DQ_K_DIV_K, (uint32_t)K_div_k}, {RTP_DQ_M, cur_m / 16},
                      {RTP_DQ_ACT, (glu ? DQ_ACT_GELU_GLU : 0u) | DQ_ACT_XB | (xb_y ? DQ_ACT_YB : 0u)}, {RTP_DQ_XB_PAR, 0}});
    else
        gen_dispatch(seq, overlay_t::OP_DQ, calls, switched, DQ_COLS,
                     {{RTP_DQ_K_DIV_K, (uint32_t)K_div_k}, {RTP_DQ_M, cur_m / 16},
                      {RTP_DQ_ACT, (glu ? DQ_ACT_GELU_GLU : 0u) | (xb_y ? DQ_ACT_YB : 0u)}});
    // XB x of core row `col` of block i of a job (its rows from x_row): per round the
    // row tiles' k slices; a job's XB rows go [K / 256 k slices][covered / 16 tiles][4608 B]
    auto xb_x_dma = [&](npu_tiles tile, npu_bd_id bd, const overlay_t::dq_job& job, const overlay_t::dq_geometry& g,
                        uint32_t i, uint32_t col, uint32_t rounds) {
        const uint32_t half = XB_GROUP_BYTES / 4;                 // 2-byte elements of half a group
        const uint64_t base = (uint64_t)job.row * Din * 9 / 16;    // the job's first element
        const uint32_t tile0 = (i * 4 * g.m + col * g.m) / 16;
        assert((uint64_t)g.covered * 72 < (1u << 20));             // the k slice stride in words
        seq->npu_dma_memcpy_nd(2, 1, MM2S, tile, bd, it_channel_0, {0, 0, 0, (uint32_t)(base + (uint64_t)tile0 * 2 * half)},
            {rounds, (uint32_t)K_div_k, g.m / 8, half}, {0, g.covered * 144, half, 1}, -1, 0, false);
    };

    auto w_bytes = [](size_t elems) { return get_quantization_byte_size(elems, flm_q4k); };
    const size_t chunk_bytes = w_bytes((size_t)desired_n * Din);   // the 64 rows of one array column
    const size_t bb = w_bytes((size_t)QXNX_ROW_BLOCK_SIZE * QXNX_COL_BLOCK_SIZE);
    const uint32_t bpr = Din / QXNX_COL_BLOCK_SIZE;

    // In flight: up to ROUND_DEPTH rounds (GLU: one task per channel per round, a BD set
    // of 3 per tile: w, y, x) or BLOCK_DEPTH blocks (plain: one block's rounds as one
    // task per channel, a BD set of 4: up to 2 w runs, y, x). A set is reused once its
    // y rows are in. A shim channel queues at most 4 tasks.
    constexpr int ROUND_DEPTH = 4, BLOCK_DEPTH = 2;
    int round = 0, outstanding = 0, blk = 0;
    bool last_block_mode = false;
    auto wait_round = [&] {
        for (int r = 0; r < 4; r++) {
            seq->npu_dma_wait(IT[r], S2MM, it_channel_0);
            seq->npu_dma_wait(IT[r + 4], S2MM, it_channel_0);
        }
        outstanding--;
    };
    for (int k : order) {
        const overlay_t::dq_job& job = jobs[k];
        const uint32_t m = geo[k].m;
        if (m != cur_m) {
            while (outstanding > 0) wait_round();
            set_core_m(seq, m);
            rtm_rearm(seq, m, glu ? glu_mode : RTM_Y_PLAIN, xmode);
            cur_m = m;
        }
        const size_t w_offset = job.w_offset, channel_bytes = job.channel_bytes;
        // W's own 64-row chunks; the ones past them (Dout rounded up) read chunk
        // g % w_chunks again, whose outputs nobody reads. Even, so that an
        // expert_channels chunk stays in its channel.
        const size_t w_chunks = job.w_rows > 0 ? (size_t)job.w_rows / desired_n : (size_t)Dout / desired_n;
        assert(!glu || job.w_rows == 0);
        assert(job.w_rows % (2 * desired_n) == 0);
        /// where array column `c` of pass `j` finds its 64 rows (plain).
        /// Both layouts keep a column's 64 rows contiguous (2 row blocks x every column
        /// block); only their starts differ. For expert_channels the row blocks go
        /// [ch0 ch0 ch1 ch1] in fours, so chunk g lands in channel g % 2 (= c % 2,
        /// columns and w_chunks being even) as that channel's g / 2'th chunk.
        auto w_chunk = [&](int j, uint32_t c) {
            const size_t g = ((size_t)j * columns + c) % w_chunks;
            if (channel_bytes == 0) return w_offset + chunk_bytes * g;
            return w_offset + (c % 2) * channel_bytes + chunk_bytes * (g / 2);
        };
        /// GLU: the first up and gate row blocks of hidden channels 32 u .. 32 u + 31.
        /// pairs: [up piece | gate piece] repeated, row block rb at (rb / 2) 2 bpr + rb % 2.
        /// expert_channels (pieces of 64 = one chunk): up piece p is chunk 2 p (channel 0's
        /// chunk p), its gate piece chunk 2 p + 1 (channel 1's chunk p), in pairs order.
        auto glu_rows = [&](uint32_t u) {
            const uint32_t r = QXNX_ROW_BLOCK_SIZE * u;
            if (channel_bytes == 0) {
                const uint32_t piece = (uint32_t)job.glu_piece;
                auto block_of = [&](uint32_t row) {
                    const uint32_t rb = row / QXNX_ROW_BLOCK_SIZE;
                    return w_offset + ((size_t)(rb / 2) * 2 * bpr + rb % 2) * bb;
                };
                const uint32_t up_row = 2 * piece * (r / piece) + r % piece;
                return std::make_pair(block_of(up_row), block_of(up_row + piece));
            }
            assert(job.glu_piece == (int)desired_n);
            const size_t up = w_offset + chunk_bytes * (r / desired_n) + (size_t)((r % desired_n) / QXNX_ROW_BLOCK_SIZE) * bb;
            return std::make_pair(up, up + channel_bytes);
        };

        // plain: a block's N_div_n rounds as one task per channel: y moves pass_cols
        // per round, x is sent again each round (the queue's repeat), w goes in runs
        // of chunks a constant stride apart (an expert's down: 2 runs on the columns
        // whose last chunk wraps around). Some 20 DMA commands per round otherwise.
        struct w_run { size_t addr, stride; uint32_t n; };
        auto runs_of = [&](uint32_t c) {
            std::vector<w_run> runs;
            for (int j = 0; j < N_div_n; j++) {
                const size_t a = w_chunk(j, c);
                if (!runs.empty()) {
                    w_run& r = runs.back();
                    if (r.n == 1 && a > r.addr && (a - r.addr) / 4 < (1u << 20)) { r.stride = a - r.addr; r.n = 2; continue; }
                    if (r.n > 1 && r.n < 63 && a == r.addr + r.stride * r.n) { r.n++; continue; }
                }
                runs.push_back({a, 0, 1});
            }
            return runs;
        };
        bool block_mode = !glu;
        std::vector<w_run> runs[8];
        if (block_mode)
            for (uint32_t c = 0; c < columns; c++) {
                runs[c] = runs_of(c);
                block_mode &= runs[c].size() <= 2;
            }
        if (block_mode != last_block_mode) {   // the two number their BD sets differently
            while (outstanding > 0) wait_round();
            last_block_mode = block_mode;
        }
        if (block_mode) {
            const uint32_t chunk_words = (uint32_t)(chunk_bytes / 4);
            uint32_t d0 = std::min<uint32_t>(1023, chunk_words / 2);
            while (chunk_words % d0) d0--;
            const uint32_t d1 = chunk_words / d0;
            assert(d1 >= 2 && d1 <= 1023);
            for (uint32_t i = 0; i < geo[k].blocks; i++, round += N_div_n) {
                const int bd_offset = (blk++ % BLOCK_DEPTH) * 4;
                const uint32_t row = job.row + i * m * 4;
                const uint32_t y_offset = row * Dy;
                const uint32_t x_offset = row * Din;
                for (uint32_t col = 0; col < 4; col++) {
                    for (uint32_t cc : {col, col + 4}) {
                        for (size_t r = 0; r < runs[cc].size(); r++) {
                            const w_run& w = runs[cc][r];
                            seq->npu_dma_memcpy_nd(sizeof(char), 2, MM2S, IT[cc], npu_bd_id(bd_offset + r), it_channel_1,
                                {0, 0, 0, (uint32_t)w.addr}, {w.n, 1, d1, d0 * 4},
                                {(uint32_t)w.stride, 0, d0 * 4, 1}, -1, 0, false, aggressive_cache);
                        }
                        seq->npu_dma_memcpy_nd(2, 0, S2MM, IT[cc], npu_bd_id(bd_offset + 2), it_channel_0,
                            {0, 0, 0, (uint32_t)(y_offset + col * m * Dy + (cc >= 4 ? half_cols : 0))},
                            {(uint32_t)N_div_n, 1, m, half_cols}, {pass_cols, 0, Dy, 1}, -1, 0, true);
                    }
                    if (xb_x) xb_x_dma(IT[2 * col], npu_bd_id(bd_offset + 3), job, geo[k], i, col, (uint32_t)N_div_n);
                    else seq->npu_dma_memcpy_nd(2, 1, MM2S, IT[2 * col], npu_bd_id(bd_offset + 3), it_channel_0,
                        {0, 0, 0, x_offset + col * m * Din},
                        {(uint32_t)N_div_n, (uint32_t)K_div_k, m, desired_k}, {0, desired_k, Din, 1}, -1, 0, false);
                }
                if (++outstanding == BLOCK_DEPTH) wait_round();
            }
            continue;
        }
        for (uint32_t i = 0; i < geo[k].blocks; i++) {
            for (int j = 0; j < N_div_n; j++, round++) {
                const int bd_offset = (round % ROUND_DEPTH) * 3;
                const uint32_t row = job.row + i * m * 4;
                const uint32_t y_offset = row * Dy + j * pass_cols;
                const uint32_t x_offset = row * Din;
                const npu_bd_id y_bd_0 = npu_bd_id(0 + bd_offset), y_bd_1 = npu_bd_id(0 + bd_offset);
                const npu_bd_id x_bd = npu_bd_id(1 + bd_offset);
                const npu_bd_id w_bd_0 = npu_bd_id(2 + bd_offset), w_bd_1 = npu_bd_id(2 + bd_offset);
                for (uint32_t col = 0; col < 4; col++) {
                    if (glu) {
                        const auto a = glu_rows(columns * j + col), b = glu_rows(columns * j + col + 4);
                        glu_gather_dma(seq, IT[col], w_bd_0, a.first, a.second, Din);
                        glu_gather_dma(seq, IT[col + 4], w_bd_1, b.first, b.second, Din);
                    } else {
                        seq->npu_dma_memcpy_nd(sizeof(char), 2, MM2S, IT[col], w_bd_0, it_channel_1,
                            {0, 0, 0, (uint32_t)w_chunk(j, col)}, {1, 1, 1, (uint32_t)chunk_bytes},
                            {0, 0, 0, 1}, -1, 0, false, aggressive_cache);
                        seq->npu_dma_memcpy_nd(sizeof(char), 2, MM2S, IT[col + 4], w_bd_1, it_channel_1,
                            {0, 0, 0, (uint32_t)w_chunk(j, col + 4)}, {1, 1, 1, (uint32_t)chunk_bytes},
                            {0, 0, 0, 1}, -1, 0, false, aggressive_cache);
                    }
                    if (xb_y) {
                        // XB y: round j is k slice j of the down's x; half h of each 16-row
                        // tile (k8 16 h .. 16 h + 15) from shim IT[col + 4 h]
                        const uint32_t half = XB_GROUP_BYTES / 4;
                        const uint64_t at = (uint64_t)job.row * Dy * 9 / 16 + (uint64_t)j * geo[k].covered * 144 +
                                            (uint64_t)(i * 4 * m + col * m) / 16 * 2 * half;
                        seq->npu_dma_memcpy_nd(2, 0, S2MM, IT[col], y_bd_0, it_channel_0, {0, 0, 0, (uint32_t)at},
                            {1, 1, m / 16, half}, {0, 0, 2 * half, 1}, -1, 0, true);
                        seq->npu_dma_memcpy_nd(2, 0, S2MM, IT[col + 4], y_bd_1, it_channel_0, {0, 0, 0, (uint32_t)(at + half)},
                            {1, 1, m / 16, half}, {0, 0, 2 * half, 1}, -1, 0, true);
                    } else {
                        seq->npu_dma_memcpy_nd(2, 0, S2MM, IT[col], y_bd_0, it_channel_0,
                            {0, 0, 0, (uint32_t)(y_offset + col * m * Dy)},
                            {1, 1, m, half_cols}, {0, 0, Dy, 1}, -1, 0, true);
                        seq->npu_dma_memcpy_nd(2, 0, S2MM, IT[col + 4], y_bd_1, it_channel_0,
                            {0, 0, 0, (uint32_t)(y_offset + col * m * Dy + half_cols)},
                            {1, 1, m, half_cols}, {0, 0, Dy, 1}, -1, 0, true);
                    }
                    if (xb_x) xb_x_dma(IT[2 * col], x_bd, job, geo[k], i, col, 1);
                    else seq->npu_dma_memcpy_nd(2, 1, MM2S, IT[2 * col], x_bd, it_channel_0,
                        {0, 0, 0, x_offset + col * m * Din},
                        {1, (uint32_t)K_div_k, m, desired_k}, {0, desired_k, Din, 1}, -1, 0, false);
                }
                if (++outstanding == ROUND_DEPTH) wait_round();
            }
        }
    }
    while (outstanding > 0) wait_round();
    // leave the switch's configuration behind (the cores get m with every run)
    if (xb_x) xb_core_x(seq, false);
    if (xb_y) xb_core_y(seq, false);
    const uint32_t xback = xb_x ? RTM_X_BF16 : RTM_X_KEEP;
    if (glu) rtm_rearm(seq, 128, xb_y ? RTM_Y_RESTORE_XB : RTM_Y_RESTORE, xback);
    else if (cur_m != 128 || xb_x) rtm_rearm(seq, 128, RTM_Y_PLAIN, xback);
    seq->cmds2seq();
}

/// \brief one sliding attention run (gen_attn_run of the overlay's host/overlay_host.hpp):
///        4 CUs of 2 columns, one q head each per round of 4 heads; a CU's q in halves
///        over its first shim's two channels, each pair of CUs' kv head (K on channel 0,
///        V on 1) from the pair's last shim, broadcast to its 16 cores. Buffers: arg 0 = o,
///        1 = q, 2 = kv (bfp16 tiles, gemma4_moe_kv_bfp16.hpp).
void gen_attn_seq(npu_sequence* seq, int from, const overlay_t::attn_shape& a) {
    static constexpr npu_tiles IT[4][2] = {{IT0, IT1}, {IT2, IT3}, {IT4, IT5}, {IT6, IT7}};
    static constexpr uint32_t lc = 16, num_cu = 4, cols = 2, gqa = 2, kv_block = 128;
    static constexpr uint32_t rows_per_round = lc * 8;
    const uint32_t L_begin = a.L_begin, window = a.window, q_stride = a.q_stride, o_stride = a.o_stride;
    const uint32_t kv_rows = a.kv_rows, heads = a.heads, dh = a.DH, row0 = a.row0;
    const uint32_t kr = gemma4_moe_kv_bfp16::row_units(dh);   // bf16 units per key row of a tile
    const uint32_t q_rows = (a.L + rows_per_round - 1) / rows_per_round * rows_per_round;
    const uint32_t chunks = q_rows / rows_per_round;
    assert(overlay_t::attn_fits(a.heads, a.kv_heads, a.DH, a.window));

    seq->clear_cmds();
    const bool switched = from != overlay_t::OP_ATTN;
    if (switched) gen_switch(seq, overlay_t::OP_ATTN, from);
    // one attn() call per round of heads
    gen_dispatch(seq, overlay_t::OP_ATTN, heads / num_cu, switched, ATTN_COLS,
                 {{RTP_AT_L_BEGIN, L_begin}, {RTP_AT_L_CHUNKS, chunks}, {RTP_AT_WINDOW, window}});

    for (uint32_t head = 0; head < heads / num_cu; head++) {
        for (uint32_t round = 0; round < chunks; round++) {
            const uint32_t Lq = L_begin + round * rows_per_round;
            const uint32_t kv_begin = Lq > window ? (Lq - window) & ~15u : 0;   // a whole 16-key tile
            // the kernel's own block count: from kv_begin past the round's last query row
            const uint32_t kv_iters = (Lq + 2 * rows_per_round - 1 - kv_begin) / kv_block;
            const uint32_t bd = (round % 2) * 8;   // double-buffered descriptors

            for (uint32_t cu = 0; cu < num_cu; cu++) {
                const uint32_t h = head * num_cu + cu;
                for (uint32_t col = 0; col < cols; col++) {
                    const uint32_t o_off = h * dh + (row0 + round * rows_per_round + col * lc * 4) * o_stride;
                    seq->npu_dma_memcpy_nd(sizeof(bf16), 0, S2MM, IT[cu][col], (npu_bd_id)(bd + 0), it_channel_0,
                                           {0, 0, 0, o_off}, {1, 1, 4 * lc, dh}, {0, 0, o_stride, 1}, -1, 0, true);
                }
                const uint32_t q_off = h * dh + (row0 + round * rows_per_round) * q_stride;
                const npu_it_channel q_chan[2] = {it_channel_0, it_channel_1};
                for (uint32_t part = 0; part < 2; part++) {
                    seq->npu_dma_memcpy_nd(sizeof(bf16), 1, MM2S, IT[cu][0], (npu_bd_id)(bd + 1 + part), q_chan[part],
                                           {0, 0, 0, q_off + part * lc * 4 * q_stride}, {1, 1, 4 * lc, dh},
                                           {0, 0, q_stride, 1}, -1, 0, false);
                }
            }
            // CUs 2i and 2i + 1 carry q heads head * 4 + 2i, + 2i + 1: kv head head * 2 + i
            for (uint32_t i = 0; i < num_cu / gqa; i++) {
                const uint32_t kv_head = head * (num_cu / gqa) + i;
                const uint32_t k_off = (kv_head * kv_rows + kv_begin) * kr;
                seq->npu_dma_memcpy_nd(sizeof(bf16), 2, MM2S, IT[i * 2 + 1][1], (npu_bd_id)(bd + 3), it_channel_0,
                                       {0, 0, 0, k_off}, {1, kv_iters, kv_block, kr},
                                       {0, kv_block * kr, kr, 1}, -1, 0, false);
                seq->npu_dma_memcpy_nd(sizeof(bf16), 2, MM2S, IT[i * 2 + 1][1], (npu_bd_id)(bd + 4), it_channel_1,
                                       {0, 0, 0, (uint32_t)(k_off + a.v_base)}, {1, kv_iters, kv_block, kr},
                                       {0, kv_block * kr, kr, 1}, -1, 0, false);
            }
            // drain the previous round while this one is in flight
            if (round > 0) {
                for (uint32_t cu = 0; cu < num_cu; cu++)
                    for (uint32_t col = 0; col < cols; col++) seq->npu_dma_wait(IT[cu][col], S2MM, it_channel_0);
            }
        }
        for (uint32_t cu = 0; cu < num_cu; cu++)
            for (uint32_t col = 0; col < cols; col++) seq->npu_dma_wait(IT[cu][col], S2MM, it_channel_0);
    }
    seq->cmds2seq();
}

/// \brief one global attention run (gen_attn_g_run of the overlay's host/overlay_host.hpp):
///        the 16 even-row cores, columns 0-3 on q head 2p and 4-7 on 2p + 1 (one kv head),
///        32 q rows per column per round of 128; a column's q and o through its own shim
///        (channel 0), the one kv stream broadcast to all 16 (K from shim 3, V from
///        shim 2, channel 1). Buffers: arg 0 = o, 1 = q, 2 = kv (bfp16 tiles).
void gen_attn_g_seq(npu_sequence* seq, int from, const overlay_t::attn_shape& a) {
    static constexpr npu_tiles IT[8] = {IT0, IT1, IT2, IT3, IT4, IT5, IT6, IT7};
    static constexpr uint32_t lc = 16, rows_per_round = lc * 8, col_rows = 32, kv_block = 128;
    const uint32_t L_begin = a.L_begin, window = a.window, q_stride = a.q_stride, o_stride = a.o_stride;
    const uint32_t kv_rows = a.kv_rows, heads = a.heads, dh = a.DH, gqa = a.heads / a.kv_heads, row0 = a.row0;
    const uint32_t kr = gemma4_moe_kv_bfp16::row_units(dh);
    const uint32_t q_rows = (a.L + rows_per_round - 1) / rows_per_round * rows_per_round;
    const uint32_t chunks = q_rows / rows_per_round;
    assert(overlay_t::attn_fits(a.heads, a.kv_heads, a.DH, a.window) && dh == 512);

    seq->clear_cmds();
    const bool switched = from != overlay_t::OP_ATTN_G;
    if (switched) gen_switch(seq, overlay_t::OP_ATTN_G, from);
    // one attn() call per pair of q heads (the odd-row cores return at once)
    gen_dispatch(seq, overlay_t::OP_ATTN_G, heads / 2, switched, ATTN_COLS,
                 {{RTP_AT_L_BEGIN, L_begin}, {RTP_AT_L_CHUNKS, chunks}, {RTP_AT_WINDOW, window}});

    for (uint32_t pair = 0; pair < heads / 2; pair++) {
        const uint32_t kv_head = 2 * pair / gqa;
        for (uint32_t round = 0; round < chunks; round++) {
            const uint32_t Lq = L_begin + round * rows_per_round;
            const uint32_t kv_begin = Lq > window ? (Lq - window) & ~15u : 0;   // a whole 16-key tile
            // the kernel's own block count: from kv_begin past the round's last query row
            const uint32_t kv_iters = (Lq + 2 * rows_per_round - 1 - kv_begin) / kv_block;
            const uint32_t bd = (round % 2) * 8;   // double-buffered descriptors
            for (uint32_t c = 0; c < 8; c++) {
                const uint32_t h = 2 * pair + c / 4;
                const uint32_t row = row0 + round * rows_per_round + col_rows * (c % 4);
                seq->npu_dma_memcpy_nd(sizeof(bf16), 0, S2MM, IT[c], (npu_bd_id)(bd + 0), it_channel_0,
                                       {0, 0, 0, h * dh + row * o_stride}, {1, 1, col_rows, dh},
                                       {0, 0, o_stride, 1}, -1, 0, true);
                seq->npu_dma_memcpy_nd(sizeof(bf16), 1, MM2S, IT[c], (npu_bd_id)(bd + 1), it_channel_0,
                                       {0, 0, 0, h * dh + row * q_stride}, {1, 1, col_rows, dh},
                                       {0, 0, q_stride, 1}, -1, 0, false);
            }
            const uint32_t k_off = (kv_head * kv_rows + kv_begin) * kr;
            seq->npu_dma_memcpy_nd(sizeof(bf16), 2, MM2S, IT3, (npu_bd_id)(bd + 3), it_channel_1,
                                   {0, 0, 0, k_off}, {1, kv_iters, kv_block, kr},
                                   {0, kv_block * kr, kr, 1}, -1, 0, false);
            seq->npu_dma_memcpy_nd(sizeof(bf16), 2, MM2S, IT2, (npu_bd_id)(bd + 4), it_channel_1,
                                   {0, 0, 0, (uint32_t)(k_off + a.v_base)}, {1, kv_iters, kv_block, kr},
                                   {0, kv_block * kr, kr, 1}, -1, 0, false);
            // drain the previous round while this one is in flight
            if (round > 0)
                for (uint32_t c = 0; c < 8; c++) seq->npu_dma_wait(IT[c], S2MM, it_channel_0);
        }
        for (uint32_t c = 0; c < 8; c++) seq->npu_dma_wait(IT[c], S2MM, it_channel_0);
    }
    seq->cmds2seq();
}

// GEMMA4_MOE_FAKE_FAIL_AT=<n>[,<n>...]: the n-th overlay run of the process (0-based) reports a failure
bool fake_fail() {
    static const std::set<long> at = [] {
        std::set<long> s;
        const char* p = std::getenv("GEMMA4_MOE_FAKE_FAIL_AT");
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
    std::cerr << "[gemma4_moe] prefill overlay run " << what << " ended with state " << (int)st
              << (detail.empty() ? "" : " (" + detail + ")") << ", not completed: running it again from a full switch"
              << std::endl;
    configured = overlay_t::OP_NONE;
    st = again();
    if (st != ERT_CMD_STATE_COMPLETED) {
        std::string message = std::string("gemma4_moe_prefill_overlay: run ") + what + " failed twice (state "
                            + std::to_string((int)st) + ")";
        if (!flm::npu::ert_failure_detail().empty()) {
            message += ": " + flm::npu::ert_failure_detail();
            flm::npu::ert_failure_detail().clear();
        }
        throw std::runtime_error(message);
    }
}

std::string shape_error(const char* what, int Din, int Dout) {
    return std::string("gemma4_moe_prefill_overlay: ") + what + " " + std::to_string(Din) + " -> "
         + std::to_string(Dout) + " is not a shape the overlay takes";
}
}  // namespace

gemma4_moe_prefill_overlay::gemma4_moe_prefill_overlay(npu_xclbin_manager* npu, const std::string& xclbin) {
    mgr = npu->register_xclbin(xclbin);
    buf_owner = mgr->create_app();
    batch_slots(1);
}

void gemma4_moe_prefill_overlay::_ensure_mm_buffers(size_t x_elems, size_t y_elems) {
    // A reallocation only changes which buffer a run is called with, never the
    // run itself (the buffers are call arguments), so dq_runs stays valid.
    if (mm_x.size() < x_elems) mm_x = buf_owner.create_bo_buffer<bf16>(x_elems);
    if (mm_y.size() < y_elems) mm_y = buf_owner.create_bo_buffer<bf16>(y_elems);
}

void gemma4_moe_prefill_overlay::dequant_mm(bf16* y, const bf16* x, int L, buffer<u8>& weights, size_t w_offset,
                                            int Din, int Dout, size_t channel_bytes, int glu_piece, int w_rows,
                                            unsigned flags) {
    if (L <= 0) return;
    if (!fits(Din, Dout)) throw std::runtime_error(shape_error("dequant_mm", Din, Dout));
    const bool glu = glu_piece > 0;
    const int Dy = glu ? Dout / 2 : Dout;
    const int y_cols = glu ? Dy : (w_rows > 0 ? w_rows : Dout);
    const int L_pad = dq_rows(L);

    // x / y in a staging buffer already (staging()) are used in place, else copied
    // through the other one
    buffer<bf16>* xs = x == mm_x.data() ? &mm_x : x == mm_y.data() ? &mm_y : nullptr;
    buffer<bf16>* ys = y == mm_x.data() ? &mm_x : y == mm_y.data() ? &mm_y : nullptr;
    if ((xs && xs->size() < (size_t)L_pad * Din) || (ys && ys->size() < (size_t)L_pad * Dy))
        throw std::runtime_error("[gemma4_moe] dequant_mm: a staging buffer in use is too small");
    if (ys && y_cols != Dy) throw std::runtime_error("[gemma4_moe] dequant_mm: w_rows into a staging buffer");
    if (!xs && !ys) _ensure_mm_buffers((size_t)L_pad * Din, (size_t)L_pad * Dy);
    else if (!xs) staging(ys == &mm_x ? 1 : 0, (size_t)L_pad * Din);
    else if (!ys) staging(xs == &mm_x ? 1 : 0, (size_t)L_pad * Dy);
    buffer<bf16>& bx = xs ? *xs : (ys == &mm_x ? mm_y : mm_x);
    buffer<bf16>& by = ys ? *ys : (&bx == &mm_x ? mm_y : mm_x);
    if (&bx == &by) throw std::runtime_error("[gemma4_moe] dequant_mm: x and y in the same staging buffer");

    // the padding rows only have to be finite; their output rows are dropped
    stopwatch sw;
    if (!xs) copy_rows(bx.data(), (size_t)Din, x, (size_t)Din, L, Din * sizeof(bf16));
    std::fill(bx.data() + (size_t)L * Din, bx.data() + (size_t)L_pad * Din, (bf16)0.0f);
    sw.lap(copy_us);
    if (!(xs && (flags & DQ_X_CLEAN))) {
        // not the whole allocation: it is sized for the largest call
        const size_t n = (size_t)L_pad * Din;
        gemma4_moe_cpu::sync_parallel(bx, true, 0, n * sizeof(bf16), [&] { bx.sync_to_device(n); });
    } else if (L_pad > L) {
        bx.sync_range_to_device_exact((size_t)L * Din * sizeof(bf16), (size_t)(L_pad - L) * Din * sizeof(bf16));
    }
    // the host may have written y's buffer since (in place, or as another call's x):
    // write those lines back now, or the sync after the run writes them over the output
    const size_t y_elems = (size_t)L_pad * Dy;
    if (!(ys && (flags & DQ_Y_CLEAN)))
        gemma4_moe_cpu::sync_parallel(by, true, 0, y_elems * sizeof(bf16), [&] { by.sync_to_device(y_elems); });
    sw.lap(sync_us);

    // the switch (if any) is part of the run, so the op the array comes from is part of the key
    auto run = [&]() {
        const dq_key key{L_pad, Din, Dout, configured, w_offset, channel_bytes, glu_piece, w_rows, 0};
        return _dq_app(key, L).run_for_state(by, bx, weights);
    };
    sw.reset();
    const auto t_run = std::chrono::steady_clock::now();
    run_again_on_failure("dequant_mm", run(), configured, run);
    record(t_run, 0, Din, Dout);
    configured = after(OP_DQ);
    sw.lap(mm_us);

    if (!(ys && (flags & DQ_Y_UNREAD)))
        gemma4_moe_cpu::sync_parallel(by, false, 0, y_elems * sizeof(bf16), [&] { by.sync_from_device(y_elems); });
    sw.lap(sync_us);
    if (!ys) copy_rows(y, (size_t)y_cols, by.data(), (size_t)Dy, L, y_cols * sizeof(bf16));
    sw.lap(copy_us);
}

npu_app& gemma4_moe_prefill_overlay::_dq_app(const dq_key& key, int L) {
    auto it = dq_runs.find(key);
    if (it == dq_runs.end()) {
        if (dq_runs.size() >= MAX_DQ_RUNS) dq_runs.clear();
        npu_app app = mgr->create_app();
        dq_job job{key.row0, L, key.w_offset, key.channel_bytes, key.glu_piece, key.w_rows};
        gen_dq_seq(app.seq(), key.from, {job}, (uint32_t)key.Din, (uint32_t)key.Dout, key.glu_piece > 0, key.xb);
        it = dq_runs.emplace(key, std::move(app)).first;
    }
    return it->second;
}

flm_rt::run gemma4_moe_prefill_overlay::start_dq_rows(buffer<bf16>& y, buffer<bf16>& x, int row0, int L, int x_rows,
                                                      buffer<u8>& weights, size_t w_offset, int Din, int Dout) {
    if (!fits(Din, Dout)) throw std::runtime_error(shape_error("dequant_mm rows", Din, Dout));
    const int L_pad = dq_rows(L);
    const size_t end = (size_t)row0 + L_pad;
    if (L <= 0 || row0 < 0 || &x == &y || !((&x == &mm_x || &x == &mm_y) && (&y == &mm_x || &y == &mm_y))
        || x.size() < end * Din || y.size() < end * Dout) {
        throw std::runtime_error("[gemma4_moe] dequant_mm rows: not two staging buffers spanning the rows");
    }
    // x rows the run computes past the data: zero (their outputs are dropped)
    const size_t z0 = (size_t)std::max(row0, x_rows);
    if (z0 < end) {
        std::fill(x.data() + z0 * Din, x.data() + end * Din, (bf16)0.0f);
        x.sync_range_to_device_exact(z0 * Din * sizeof(bf16), (end - z0) * Din * sizeof(bf16));
    }
    dq_rows_run = dq_pending{dq_key{L_pad, Din, Dout, configured, w_offset, 0, 0, 0, row0}, L, &y, &x, &weights,
                             std::chrono::steady_clock::now()};
    flm_rt::run run = _dq_app(dq_rows_run.key, L).create_run(y, x, weights);
    run.start();
    configured = after(OP_DQ);
    return run;
}

flm_rt::run gemma4_moe_prefill_overlay::start_dq_xb(buffer<bf16>& y, buffer<bf16>& xb, int row0, int L,
                                                    buffer<u8>& weights, size_t w_offset, int Din, int Dout,
                                                    int glu_piece, bool yxb) {
    if (!fits(Din, Dout)) throw std::runtime_error(shape_error("dequant_mm xb", Din, Dout));
    const int L_pad = dq_rows(L, true);
    const bool glu = glu_piece > 0;
    yxb = yxb && glu;
    const size_t end = (size_t)row0 + L_pad, Dy = glu ? Dout / 2 : Dout;
    if (L <= 0 || row0 < 0 || &xb == &y || Din % 256 != 0 || (yxb && Dy % 256 != 0) || xb.size() < end * Din * 9 / 16
        || y.size() < (yxb ? end * Dy * 9 / 16 : end * Dy))
        throw std::runtime_error("[gemma4_moe] dequant_mm xb: buffers not spanning the rows");
    const unsigned mode = yxb ? DQ_XB_X | DQ_XB_Y : DQ_XB_X;
    dq_rows_run = dq_pending{dq_key{L_pad, Din, Dout, configured, w_offset, 0, glu_piece, 0, row0, mode}, L, &y, &xb,
                             &weights, std::chrono::steady_clock::now()};
    flm_rt::run run = _dq_app(dq_rows_run.key, L).create_run(y, xb, weights);
    run.start();
    configured = after(OP_DQ);
    return run;
}

void gemma4_moe_prefill_overlay::wait_dq_rows(flm_rt::run& run) {
    dq_pending& p = dq_rows_run;
    run_again_on_failure("dequant_mm rows", wait_keeping_host_marks(run), configured, [&]() {
        dq_key key = p.key;
        key.from = configured;   // from a full switch now
        return _dq_app(key, p.L).run_for_state(*p.y, *p.x, *p.w);
    });
    configured = after(OP_DQ);
    record(p.t0, 0, p.key.Din, p.key.Dout);
}

bf16* gemma4_moe_prefill_overlay::staging(int index, size_t elems) {
    return batch_buffer(index == 0 ? 0 : 1, elems).data();
}

buffer<bf16>& gemma4_moe_prefill_overlay::batch_buffer(int index, size_t elems) {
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

void gemma4_moe_prefill_overlay::batch_slots(int n) {
    while ((int)slots.size() < n) {
        auto s = std::make_unique<batch_slot>();
        s->app = mgr->create_app();
#if !defined(FLM_USE_HRX)
        // a batch's sequence changes every call: the slot's writer puts it down with
        // its ELF text (the other runs are built once); the ELF of any other words
        // from launch::txn::to_elf, several times faster than aiebu
        s->words = std::make_unique<dq_seq_writer>(s->app.seq()->device_gen);
        s->app.set_elf_writer([sp = s.get()](const uint32_t* w, size_t n) {
            const dq_seq_writer& d = *sp->words;
            if (n == d.txn.size() && std::equal(w, w + n, d.txn.begin())) return launch::txn::elf_of(d.elf);
            return launch::txn::to_elf(std::vector<uint32_t>(w, w + n));
        });
#endif
        slots.push_back(std::move(s));
    }
}

int gemma4_moe_prefill_overlay::dq_rows(int rows, bool xb) { return (int)pick_geometry((uint32_t)rows, xb).covered; }

void gemma4_moe_prefill_overlay::to_bfp16(uint8_t* out, const bf16* x, int Din) {
    // 32 values (4 blocks of 8, one per 128-bit lane) at a time, in 16-bit lanes:
    // E = the block's largest exponent, q = RNE(sig >> (E - e + 1)) with sig the
    // 8-bit significand (0 for a zero / denormal); a positive element at E whose
    // significand is 0xFF would round to 128: then E + 1 for its whole block
    assert(Din % 32 == 0);
    const __m512i ff = _mm512_set1_epi16(0xFF), one = _mm512_set1_epi16(1), nine = _mm512_set1_epi16(9);
    const __m512i hidden = _mm512_set1_epi16(0x80), top = _mm512_set1_epi16(0x7F);
    auto block_max = [](__m512i v) {   // max over each 128-bit lane's 8 words
        v = _mm512_max_epu16(v, _mm512_shuffle_epi32(v, (_MM_PERM_ENUM)0x4E));
        v = _mm512_max_epu16(v, _mm512_shuffle_epi32(v, (_MM_PERM_ENUM)0xB1));
        return _mm512_max_epu16(v, _mm512_shufflehi_epi16(_mm512_shufflelo_epi16(v, 0xB1), 0xB1));
    };
    for (int k = 0; k < Din; k += 32, out += 36) {
        const __m512i b = _mm512_loadu_si512(x + k);
        const __m512i e = _mm512_and_si512(_mm512_srli_epi16(b, 7), ff);
        const __mmask32 nz = _mm512_test_epi16_mask(e, e);
        const __m512i sig = _mm512_maskz_mov_epi16(nz, _mm512_or_si512(_mm512_and_si512(b, top), hidden));
        __m512i E = block_max(e);
        // the round-up to 128: sign 0, exponent E (non-zero), significand 0x7F
        const __mmask32 up = _mm512_mask_cmpeq_epi16_mask(nz & _mm512_cmpeq_epi16_mask(e, E),
                                                          _mm512_and_si512(b, _mm512_set1_epi16((short)0x807F)), top);
        E = _mm512_add_epi16(E, block_max(_mm512_maskz_mov_epi16(up, one)));
        const __m512i s = _mm512_min_epu16(_mm512_add_epi16(_mm512_sub_epi16(E, e), one), nine);
        // (sig + 2^(s-1) - 1 + ((sig >> s) & 1)) >> s
        const __m512i odd = _mm512_and_si512(_mm512_srlv_epi16(sig, s), one);
        const __m512i half = _mm512_sub_epi16(_mm512_sllv_epi16(one, _mm512_sub_epi16(s, one)), one);
        __m512i q = _mm512_srlv_epi16(_mm512_add_epi16(_mm512_add_epi16(sig, half), odd), s);
        q = _mm512_mask_sub_epi16(q, _mm512_movepi16_mask(b), _mm512_setzero_si512(), q);
        alignas(32) int8_t qb[32];
        _mm256_store_si256(reinterpret_cast<__m256i*>(qb), _mm512_cvtepi16_epi8(q));
        alignas(64) uint16_t Eb[32];
        _mm512_store_si512(Eb, E);
        for (int g = 0; g < 4; g++) {
            out[9 * g] = (uint8_t)Eb[8 * g];
            memcpy(out + 9 * g + 1, qb + 8 * g, 8);
        }
    }
}

void gemma4_moe_prefill_overlay::xb_tile(uint8_t* out, const uint8_t* const rows[16], int ks) {
    alignas(64) uint8_t t[XB_GROUP_BYTES];
    for (int r = 0; r < 16; r++) {
        if (!rows[r]) {
            for (int k8 = 0; k8 < 32; k8++) memset(t + k8 * 144 + r * 9, 0, 9);
            continue;
        }
        const uint8_t* src = rows[r] + (size_t)ks * 288;
        for (int k8 = 0; k8 < 32; k8++) memcpy(t + k8 * 144 + r * 9, src + k8 * 9, 9);
    }
    assert(reinterpret_cast<uintptr_t>(out) % 64 == 0);
    for (uint32_t i = 0; i < XB_GROUP_BYTES / 64; i++)
        _mm512_stream_si512(reinterpret_cast<__m512i*>(out) + i, _mm512_load_si512(reinterpret_cast<const __m512i*>(t) + i));
}

void gemma4_moe_prefill_overlay::from_xb(bf16* out, const uint8_t* xb, int covered, int Din, int rows) {
    for (int r = 0; r < rows; r++)
        for (int k8 = 0; k8 < Din / 8; k8++) {
            // [k slice][16-row tile][k8 of the slice][row of the tile][E, 8 q]: q 2^(E - 133)
            const uint8_t* b = xb + (size_t)(k8 / 32) * covered * 288 + (size_t)(r / 16) * XB_GROUP_BYTES +
                               (size_t)(k8 % 32) * 144 + (size_t)(r % 16) * 9;
            const float scale = std::ldexp(1.0f, (int)b[0] - 133);
            for (int i = 0; i < 8; i++) out[(size_t)r * Din + 8 * k8 + i] = bf16((float)(int8_t)b[1 + i] * scale);
        }
}

void gemma4_moe_prefill_overlay::prepare_batch(int slot, const std::vector<dq_job>& jobs, int Din, int Dout, int from,
                                               bool glu, unsigned xb) {
    if (!fits(Din, Dout)) throw std::runtime_error(shape_error("dequant_mm batch", Din, Dout));
    // a run made again (run_batch) writes its slot on the NPU thread, maybe while the
    // writer thread writes another
    std::lock_guard<std::mutex> lock(prepare_mutex);
    batch_slot& s = *slots.at(slot);
    size_t rows = 0;
    for (const dq_job& job : jobs) rows = std::max(rows, (size_t)job.row + dq_rows(job.rows, xb != 0));
    s.x_elems = (xb & DQ_XB_X) == DQ_XB_X ? rows * Din * 9 / 16 : rows * Din;
    s.y_elems = glu && (xb & DQ_XB_Y) == DQ_XB_Y ? rows * Dout / 2 * 9 / 16 : rows * (glu ? Dout / 2 : Dout);
    s.from = from;
    if (&s.jobs != &jobs) s.jobs = jobs;
    s.Din = Din;
    s.Dout = Dout;
    s.glu = glu;
    s.xb = xb;
    if (jobs.empty()) return;

    // A batch's jobs (experts, their token counts) change with every prompt, so its
    // sequence is written for each call into the slot's reused app: the app rebuilds
    // its kernel when the sequence changes.
    stopwatch sw;
#if defined(FLM_USE_HRX)
    gen_dq_seq(s.app.seq(), from, jobs, (uint32_t)Din, (uint32_t)Dout, glu, xb);
#else
    gen_dq_seq(s.words.get(), from, jobs, (uint32_t)Din, (uint32_t)Dout, glu, xb);
    s.app.seq()->from_vector(s.words->txn);
#endif
    sw.lap(seq_us);
    s.app.update_ctrl_seq();
    sw.lap(elf_us);
}

void gemma4_moe_prefill_overlay::run_batch(int slot, buffer<bf16>& y, buffer<bf16>& x, buffer<u8>& weights,
                                           unsigned sync) {
    batch_slot& s = *slots.at(slot);
    if (s.x_elems == 0) return;
    if (s.from != configured) {
        throw std::logic_error("gemma4_moe_prefill_overlay: batch run prepared for another op of the array");
    }
    assert(x.size() >= s.x_elems && y.size() >= s.y_elems);
    stopwatch sw;
    if (sync & SYNC_X)
        gemma4_moe_cpu::sync_parallel(x, true, 0, s.x_elems * sizeof(bf16), [&] { x.sync_to_device(s.x_elems); });
    sw.lap(sync_us);
    const auto t_run = std::chrono::steady_clock::now();
    run_again_on_failure("dequant_mm batch", s.app.run_for_state(y, x, weights), configured, [&]() {
        prepare_batch(slot, s.jobs, s.Din, s.Dout, configured, s.glu, s.xb);   // from a full switch now
        return s.app.run_for_state(y, x, weights);
    });
    configured = after(OP_DQ);
    if (record_timeline) {
        int blocks = 0, rows = 0;
        for (const dq_job& job : s.jobs) {
            const dq_geometry g = pick_geometry((uint32_t)job.rows, s.xb != 0);
            blocks += (int)g.blocks;
            rows += (int)g.covered;
        }
        record(t_run, 1, s.Din, s.Dout, blocks, rows, (int)s.jobs.size());
    }
    sw.lap(run_us);
    if (sync & SYNC_Y)
        gemma4_moe_cpu::sync_parallel(y, false, 0, s.y_elems * sizeof(bf16), [&] { y.sync_from_device(s.y_elems); });
    sw.lap(sync_us);
}

npu_app& gemma4_moe_prefill_overlay::_attn_app(const attn_shape& a, int from) {
    if (!attn_fits(a.heads, a.kv_heads, a.DH, a.window) || a.L <= 0 || a.L_begin < 0) {
        throw std::runtime_error("gemma4_moe_prefill_overlay: attention shape the overlay does not take");
    }
    const int q_rows = (a.L + 127) / 128 * 128;
    const attn_key key{a.L_begin, q_rows, a.q_stride, a.o_stride, a.kv_rows, a.heads, a.kv_heads, a.DH, a.window,
                       from, a.v_base, a.row0};
    auto it = attn_runs.find(key);
    if (it == attn_runs.end()) {
        if (attn_runs.size() >= MAX_ATTN_RUNS) attn_runs.clear();
        npu_app app = mgr->create_app();
        if (attn_op(a.DH) == OP_ATTN_G) gen_attn_g_seq(app.seq(), from, a);
        else gen_attn_seq(app.seq(), from, a);
        it = attn_runs.emplace(key, std::move(app)).first;
    }
    return it->second;
}

flm_rt::run gemma4_moe_prefill_overlay::start_attention(buffer<bf16>& o, buffer<bf16>& q, buffer<bf16>& kv,
                                                        const attn_shape& a) {
    flm_rt::run run = _attn_app(a, configured).create_run(o, q, kv);
    attn_t0 = std::chrono::steady_clock::now();
    run.start();
    configured = after(attn_op(a.DH));
    return run;
}

void gemma4_moe_prefill_overlay::wait_attention(flm_rt::run& run, buffer<bf16>& o, buffer<bf16>& q,
                                                buffer<bf16>& kv, const attn_shape& a) {
    run_again_on_failure("attention", wait_keeping_host_marks(run), configured, [&]() {
        return _attn_app(a, configured).run_for_state(o, q, kv);   // from a full switch now
    });
    configured = after(attn_op(a.DH));
    record(attn_t0, 2, a.DH, a.L);
}
