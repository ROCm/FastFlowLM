// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file gemma4_moe_seq_writer.hpp
/// \brief dq_seq_writer: the calls of npu_sequence that the dequant_mm sequences make
///        (rtp_write, npu_maskwrite, npu_dma_memcpy_nd, npu_dma_wait), written
///        straight into the sequence's words, and into their ELF form alongside
/// \note A batched expert run's sequence is new for every run, some 30k commands
///       for a 2K prompt's first up|gate run: npu_sequence keeps each command as an
///       object (with its arguments copied into vectors) and launch::txn::to_elf parses
///       the words into ops again, ~2.4 ms in all; this writer ~10x less. It puts
///       each command's words down with the same npu_cmd structs (to_npu), so the
///       words are those of npu_sequence for the same calls, and the ELF text and
///       relocations those of launch::txn::elf_text for them.
/// \note Register writes to consecutive registers of one block (a memtile's BDs, one
///       core BD, a core's data memory) go down as one BlockWrite (runs of 3 words or
///       more): the command processor takes ~70 ns per op, a BlockWrite ~60 ns plus
///       ~4 ns per word. Same registers, values and order (GEMMA4_MOE_MERGE_WRITES=0:
///       every write its own op).
#pragma once

#if !defined(FLM_USE_HRX)
#include <array>
#include <cstdint>
#include <cstdlib>
#include <vector>
#include "npu_utils/npu_utils.hpp"
#include "launch/txn/elf.hpp"

class dq_seq_writer {
public:
    using dims = std::array<uint32_t, 4>;
    static constexpr bool merges_writes = true;   ///< consecutive register writes become BlockWrites

    std::vector<uint32_t> txn;     ///< the instruction stream, as npu_sequence::dump() gives it
    launch::txn::ElfText elf;      ///< the same as launch::txn::elf_text(txn) gives it

    explicit dq_seq_writer(npu_device device_gen) {
        npu_sequence empty(device_gen);
        const auto header = empty.dump();
        h0 = header.first[0];
        h1 = header.first[1];
        clear_cmds();
    }

    void clear_cmds() {
        run.clear();
        txn.assign({h0, h1, 0, 0});
        elf.words.assign({h0, h1, 0, 0});
        elf.relocations.clear();
        ops = patches = 0;
    }

    /// \brief the op counts and sizes into both headers
    void cmds2seq() {
        flush();
        txn[2] = ops + patches;
        txn[3] = (uint32_t)(4 * txn.size());
        elf.words[2] = ops;
        elf.words[3] = (uint32_t)(4 * elf.words.size());
    }

    void rtp_write(npu_tiles tile, uint32_t addr, uint32_t value) {
        const uint32_t row = (tile >> 4) & 0xF, col = tile & 0xF;
        const uint32_t g = merge ? block_of(row, addr) : 0;
        if (g) {
            const uint32_t at = (row << npu_write_cmd::bd_row_shift) | (col << npu_write_cmd::bd_col_shift) | addr;
            const uint32_t tg = g | (at & ~0xFFFFFu);
            if (run.empty() || tg != run_block || at != run_addr + 4 * (uint32_t)run.size()) {
                flush();
                run_addr = at;
                run_block = tg;
            }
            run.push_back(value);
            return;
        }
        flush();
        write(row, col, addr, value);
    }

    void npu_maskwrite(npu_tiles tile, uint32_t addr, uint32_t value, uint32_t mask) {
        npu_maskwrite_cmd c{};
        c.row = (tile >> 4) & 0xF;
        c.col = tile & 0xF;
        c.addr = addr;
        c.value = value;
        c.mask = mask;
        put(c);
    }

    void npu_dma_wait(npu_tiles tile, dma_direction channel_direction, npu_it_channel it_channel) {
        npu_wait_cmd c{};
        c.wait_row = (tile >> 4) & 0xF;
        c.wait_col = tile & 0xF;
        c.channel_direction = channel_direction;
        c.wait_channel = it_channel;
        put(c);
    }

    /// \brief npu_sequence::npu_dma_memcpy_nd (same arguments, same words)
    void npu_dma_memcpy_nd(int elem_size, int arg_idx, dma_direction channel_direction, npu_tiles tile,
                           npu_bd_id bd_id, npu_it_channel it_channel, dims offset, dims size, dims stride,
                           int packet_id = -1, int packet_type = 0, bool issue_token = false,
                           cache_flag_t cache_flag = normal_cache, int shm_control_packet_id = 15,
                           bool submit_to_queue = true, int out_of_order_id = 0) {
        assert(elem_size <= 4);
        flush();
        const uint32_t row = (tile >> 4) & 0xF, col = tile & 0xF;
        if (channel_direction == S2MM) issue_token = true;
        if (elem_size == 1 || elem_size == 2) {   // in words
            const uint32_t shift = elem_size == 1 ? 2 : 1;
            elem_size = 4;
            size[3] >>= shift;
            offset[3] >>= shift;
            for (int i = 2; i >= 0; i--) stride[i] >>= shift;
        }
        npu_dma_block_cmd cmd{};
        cmd.row = row;
        cmd.col = col;
        cmd.bd_id = bd_id;
        cmd.is_linear = size[1] == 1 && size[2] == 1;
        cmd.buffer_offset = 0;
        cmd.buffer_length = size[3] * size[2] * size[1];
        cmd.packet_enable = packet_id != -1;
        cmd.out_of_order_id = out_of_order_id;
        cmd.packet_id = cmd.packet_enable ? packet_id : 0;
        cmd.packet_type = cmd.packet_enable ? packet_type : 0;
        if (cmd.is_linear) {
            cmd.dim0_size = 0;
            cmd.dim0_stride = 1;
            cmd.dim1_size = 0;
            cmd.dim1_stride = 1;
            cmd.dim2_size = 0;
            cmd.dim2_stride = 1;
            cmd.iter_size = 1;
            cmd.iter_stride = 1;
        } else {
            constexpr uint32_t wrap = 1u << 10, step = 1u << 20;
            if (size[3] > wrap || size[2] > wrap || size[1] > wrap || stride[3] > step || stride[2] > step || stride[1] > step)
                header_print("ERROR", ": dequant_mm DMA dimension out of range");
            cmd.dim0_size = size[3];
            cmd.dim0_stride = size[3] != 1 ? stride[3] : 1;
            cmd.dim1_size = size[2];
            cmd.dim1_stride = size[2] != 1 ? stride[2] : 1;
            cmd.dim2_size = size[1];
            cmd.dim2_stride = size[1] != 1 ? stride[1] : 1;
            cmd.iter_size = size[0];
            cmd.iter_stride = 1;
            if (size[0] > 1 && stride[0] == 0) cmd.iter_size = 1;
            else if (size[0] > 1) cmd.iter_stride = stride[0];
        }
        if (cmd.iter_size >= 64) {
            std::cerr << "iter size too big" << std::endl;
            exit(-1);
        }
        cmd.next_bd_id = 0;
        cmd.valid_bd = 1;
        cmd.cache_flag = cache_flag;
        cmd.issue_token = issue_token;
        cmd.get_lock_rel_val = 128;
        cmd.get_lock_rel_id = 0;
        cmd.get_lock_acq_enable = 0;
        cmd.get_lock_acq_val = 0;
        cmd.get_lock_acq_id = 0;
        const size_t bd_at = elf.words.size();
        put(cmd);

        // the address patch: an op of the stream; in the ELF a relocation of the BD
        // (its address bits zero), as launch::txn::elf_text makes of it
        npu_ddr_cmd ddr{};
        ddr.row = row;
        ddr.col = col;
        ddr.bd_id = bd_id;
        ddr.arg_offset = offset[3];
        for (int i = 2; i >= 0; i--) ddr.arg_offset += offset[i] * stride[i];
        ddr.arg_offset *= elem_size;
        ddr.arg_idx = arg_idx;
        ddr.to_npu(txn);
        patches++;
        const size_t bd = bd_at + 4;   // BD word 0, past the BlockWrite's 4 header words
        elf.words[bd + 1] &= 3u;
        elf.words[bd + 2] &= 0xFFFF0000u;
        elf.relocations.push_back({(uint32_t)(4 * bd), (uint32_t)arg_idx + 3, ddr.arg_offset});

        if (issue_token) {
            npu_issue_token_cmd t{};
            t.row = row;
            t.col = col;
            t.channel_direction = channel_direction;
            t.channel_id = it_channel;
            t.controller_packet_id = shm_control_packet_id;
            put(t);
        }
        if (submit_to_queue) {
            npu_write_cmd q{};
            q.row = row;
            q.col = col;
            q.channel_direction = channel_direction;
            q.could_be_push_queue = true;
            q.channel_id = it_channel;
            q.repeat_count = size[0] - 1;
            q.issue_token = issue_token;
            q.bd_id = bd_id;
            put(q);
        }
    }

private:
    uint32_t h0 = 0, h1 = 0;
    uint32_t ops = 0, patches = 0;   // ops but the address patches; the patches
    const bool merge = !std::getenv("GEMMA4_MOE_MERGE_WRITES") || std::atoi(std::getenv("GEMMA4_MOE_MERGE_WRITES")) != 0;
    std::vector<uint32_t> run;       // the values of the writes not put down yet: consecutive
    uint32_t run_addr = 0, run_block = 0;   // registers from run_addr (tile bits in), of block run_block

    /// \brief the block whose registers can go down in one BlockWrite (0: none)
    static uint32_t block_of(uint32_t row, uint32_t addr) {
        if (row == 1 && addr >= 0xA0000 && addr < 0xA0000 + 48 * 0x20) return 1;   // a memtile's 48 BDs
        if (row >= 2 && addr >= 0x1D000 && addr < 0x1D200) return addr & ~0x1Fu;    // one core BD
        if (row >= 2 && addr < 0x10000) return 2;                                     // core data memory
        return 0;
    }

    void write(uint32_t row, uint32_t col, uint32_t addr, uint32_t value) {
        npu_write_cmd c{};
        c.row = row;
        c.col = col;
        c.reg_addr = addr;
        c.value = value;
        c.could_be_push_queue = false;
        put_now(c);
    }

    /// \brief the pending writes: one BlockWrite, or single writes below 3 words
    void flush() {
        if (run.empty()) return;
        if (run.size() < 3) {
            const uint32_t row = (run_addr >> npu_write_cmd::bd_row_shift) & npu_write_cmd::bd_row_mask;
            const uint32_t col = (run_addr >> npu_write_cmd::bd_col_shift) & npu_write_cmd::bd_col_mask;
            for (size_t k = 0; k < run.size(); k++) write(row, col, (run_addr & 0xFFFFF) + 4 * (uint32_t)k, run[k]);
        } else {
            const size_t at = txn.size();
            txn.insert(txn.end(), {(uint32_t)XAIE_IO_BLOCKWRITE, 0u, run_addr, (uint32_t)(4 + run.size()) * 4});
            txn.insert(txn.end(), run.begin(), run.end());
            elf.words.insert(elf.words.end(), txn.begin() + (ptrdiff_t)at, txn.end());
            ops++;
        }
        run.clear();
    }

    /// \brief one command's words into the stream and its ELF text
    template <typename Cmd>
    void put(Cmd& c) {
        flush();
        put_now(c);
    }

    template <typename Cmd>
    void put_now(Cmd& c) {
        const size_t at = txn.size();
        c.to_npu(txn);
        elf.words.insert(elf.words.end(), txn.begin() + (ptrdiff_t)at, txn.end());
        ops++;
    }
};
#endif
