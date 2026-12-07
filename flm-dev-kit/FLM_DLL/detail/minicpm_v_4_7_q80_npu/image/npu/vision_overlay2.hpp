// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

// Host side of the MiniCPM-V-4.7 q80 vision overlay (FLM_DLL npu_sequence). See ../README.md.
//
// The array rests in the matmul setup. A matmul run = [dispatcher words + go lock] + its usual sequence;
// an attention run = [switch mm -> attn] + [dispatcher words + go lock] + its usual sequence + [switch attn -> mm]
// (attn: OP_ATTN, 64 query rows per core, or OP_ATTN48, 48)
// (the first switch only on a call's first dispatch, the last only on its last). A full switch to mm is its own
// small run, used when the array state is unknown (fresh load, another xclbin ran, a failed run).
#pragma once
#include <cstdint>
#include <set>
#include <tuple>
#include <vector>
#include "npu_utils/npu_instr_utils.hpp"
#include "vision_overlay2_configs.hpp"
#include "vision_overlay2_layout.hpp"

namespace mcv_q80_overlay2 {

using namespace mcv_q80_overlay2_layout;

constexpr int OP_NONE = 0;     // nothing configured: after a fresh load, or after another xclbin ran
constexpr uint32_t CORE_LOCK_BASE = 0x1F000;
constexpr uint32_t GO_LOCK_REG = CORE_LOCK_BASE + 16 * OP_LOCK;
constexpr uint32_t DMA_CTRL_RESET = 0x2;
constexpr int ROWS = 4, COLS = 8;

inline const op_config& config_of(int op) {
    return op == OP_MM ? op_mm : op == OP_ATTN ? op_attn : op_attn48;
}

inline bool is_op(int op) {
    return op == OP_MM || op == OP_ATTN || op == OP_ATTN48;
}

using reg_key = std::tuple<uint32_t, uint32_t, uint32_t>;   // col, row, offset

template <typename Get>
inline std::vector<reg_key> union_of(Get get) {
    std::set<reg_key> all;
    for (const op_config* cfg : {&op_mm, &op_attn, &op_attn48}) {
        for (const reg_write& w : get(*cfg)) {
            all.insert({w.col, w.row, w.offset});
        }
    }
    return {all.begin(), all.end()};
}

inline uint32_t value_in(const std::vector<reg_write>& regs, const reg_key& key) {
    for (const reg_write& w : regs) {
        if (w.col == std::get<0>(key) && w.row == std::get<1>(key) && w.offset == std::get<2>(key)) {
            return w.value;
        }
    }
    return 0;
}

inline void write_reg(npu_sequence& seq, uint32_t row, uint32_t col, uint32_t offset, uint32_t value) {
    seq.rtp_write(get_tile(row, col), offset, value);
}

/// @brief configure the array for op `to`
/// @param from the op configured now, or OP_NONE (then every channel is reset and every
///        route written, not only those that differ)
inline void gen_switch(npu_sequence& seq, int to, int from) {
    static const std::vector<reg_key> sw_regs = union_of([](const op_config& c) -> const auto& { return c.sw; });
    static const std::vector<reg_key> lock_regs = union_of([](const op_config& c) -> const auto& { return c.locks; });
    const op_config& cfg = config_of(to);
    const bool full = !is_op(from);

    auto reset = [&](uint32_t row, uint32_t col, uint32_t offset) {
        seq.npu_maskwrite(get_tile(row, col), offset, DMA_CTRL_RESET, DMA_CTRL_RESET);
        seq.npu_maskwrite(get_tile(row, col), offset, 0, DMA_CTRL_RESET);
    };
    if (full) {
        for (const reg_write& ch : all_channels) {
            reset(ch.row, ch.col, ch.offset);
        }
    } else {
        for (const chain_start& s : config_of(from).starts) {
            reset(s.row, s.col, s.ctrl_offset);
        }
    }
    for (const reg_key& key : sw_regs) {
        const uint32_t v = value_in(cfg.sw, key);
        if (!full && v == value_in(config_of(from).sw, key)) {
            continue;
        }
        write_reg(seq, std::get<1>(key), std::get<0>(key), std::get<2>(key), v);
    }
    for (const mask_write& m : cfg.mux) {
        seq.npu_maskwrite(get_tile(m.row, m.col), m.offset, m.value, m.mask);
    }
    // the ops use the same BD numbers, so the target's BDs are written at every switch
    for (const reg_block& b : cfg.bds) {
        for (size_t i = 0; i < b.words.size(); i++) {
            write_reg(seq, b.row, b.col, b.offset + 4 * (uint32_t)i, b.words[i]);
        }
    }
    for (const reg_key& key : lock_regs) {
        if (std::get<1>(key) >= 2 && std::get<2>(key) == GO_LOCK_REG) {
            continue;
        }
        write_reg(seq, std::get<1>(key), std::get<0>(key), std::get<2>(key), value_in(cfg.locks, key));
    }
    for (const chain_start& s : cfg.starts) {
        write_reg(seq, s.row, s.col, s.queue_offset, s.queue_value);
        write_reg(seq, s.row, s.col, s.ctrl_offset, s.ctrl_value);
    }
    // the core DMA's w chain restarts at buffer 0: the matmul's next call must start there too (k_slice 128 leaves
    // the chain on either buffer at the end of a call)
    if (to == OP_MM) {
        for (int r = 0; r < ROWS; r++) {
            for (int c = 0; c < COLS; c++) {
                write_reg(seq, r + 2, c, DISPATCH_ADDR + 8, 1);
            }
        }
    }
}

/// @brief dispatcher words + go lock: what every run of `op` needs, appended to `seq`
/// @param calls how many times each core calls the op's kernel in this run
///              (mm: N / tile_N strips; attention: segments x heads / 4)
inline void gen_go(npu_sequence& seq, int op, uint32_t calls) {
    for (int r = 0; r < ROWS; r++) {
        for (int c = 0; c < COLS; c++) {
            write_reg(seq, r + 2, c, DISPATCH_ADDR, (uint32_t)op);
            write_reg(seq, r + 2, c, DISPATCH_ADDR + 4, calls);
        }
    }
    for (int r = 0; r < ROWS; r++) {
        for (int c = 0; c < COLS; c++) {
            write_reg(seq, r + 2, c, GO_LOCK_REG, 1);
        }
    }
}

/// @brief `op_seq` becomes prefix + op_seq + suffix (instruction words: 4-word header, then the ops);
///        an empty prefix or suffix (header only) is skipped
inline void join(npu_sequence& op_seq, npu_sequence* prefix, npu_sequence* suffix) {
    auto [op_words, op_len] = op_seq.dump();
    std::vector<uint32_t> joined(op_words, op_words + 4);
    uint32_t count = op_words[2];
    auto add = [&](uint32_t* w, size_t n) {
        if (n <= 4) return;
        count += w[2];
        joined.insert(joined.end(), w + 4, w + n);
    };
    if (prefix) { auto [w, n] = prefix->dump(); add(w, n); }
    joined.insert(joined.end(), op_words + 4, op_words + op_len);
    if (suffix) { auto [w, n] = suffix->dump(); add(w, n); }
    joined[2] = count;
    joined[3] = (uint32_t)(joined.size() << 2);
    op_seq.from_vector(joined);
}

} // namespace mcv_q80_overlay2
