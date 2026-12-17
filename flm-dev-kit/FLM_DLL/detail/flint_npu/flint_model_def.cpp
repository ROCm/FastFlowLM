// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file flint_model_def.cpp
/// \brief weight loaders for RecursiveSI Flint 1.1 (40B-A2.5B)
/// \note Ported from FLM_Xclbin/Flint/{moe,dense}_decoding/host and
///       lm_head_npu_bin/host/host.cpp. A Q4_K tensor in model.q4nx is row blocks
///       of 32 rows, each row block's 256-column blocks back to back, so "rows a..b"
///       of a tensor is one contiguous byte range.
#include <omp.h>
#include <array>
#include "flint_model_def.hpp"

namespace {

constexpr size_t Q4K_BLOCK = flint_desc::Q4K_BLOCK_BYTES;

/// Lays a quantized weight out in the order the proj engine reads it: rows of
/// blocks are taken vertical_blocks at a time and interleaved block by block,
/// so one shim BD streams the blocks of vertical_blocks proj cores together.
void reorder_cpy(u8* dst, const u8* src, size_t src_bytes, int col, size_t a_block_size, int vertical_blocks = 2) {
    const int blocks_per_row = col / QXNX_COL_BLOCK_SIZE;
    const size_t row_bytes = a_block_size * blocks_per_row;    // one 32-row block row
    const int rows = (int)(src_bytes / row_bytes);
    const u8* src_end = src + src_bytes;

    u8* dst_ptr = dst;
    std::vector<const u8*> src_ptr(vertical_blocks);
    for (int i = 0; i < vertical_blocks; i++)
        src_ptr[i] = src + i * row_bytes;

    for (int r = 0; r < rows; r += vertical_blocks) {
        for (int c = 0; c < blocks_per_row; c++) {
            for (int i = 0; i < vertical_blocks; i++) {
                memcpy(dst_ptr, src_ptr[i], a_block_size);
                dst_ptr += a_block_size;
                src_ptr[i] += a_block_size;
            }
        }
        for (int i = 0; i < vertical_blocks; i++) {
            src_ptr[i] += (vertical_blocks - 1) * row_bytes;
            if (src_ptr[i] + row_bytes > src_end)
                src_ptr[i] = src;   // useless padding
        }
    }
}

/// Q4_K blocks (32 rows x 256 columns, 4736 B) from the q4nx order into the order
/// of moe_decoding's int8-mmul kernel (_Q4K_x_int8 in kernels/q4_core.h), in place:
///   qs     [256 columns][16 B]  -> [k step 16][half t 2][16 columns][8 B]
///          (byte b of a column holds rows 2b, 2b + 1; half t = rows 16t .. 16t+15)
///   scales [group 8][32 rows]   -> [h 2][t 2][a 4][16 rows], group = 4h + a
///   mins, S, M unchanged.
/// One B matrix of the mmul (16 columns x 16 rows) is then 128 contiguous bytes.
void q4k_relayout_for_mmul(u8* data, size_t bytes) {
    constexpr size_t SCALES = 0, QS = 512;
    assert(bytes % Q4K_BLOCK == 0);
    const int64_t n_blocks = (int64_t)(bytes / Q4K_BLOCK);
    // every block is independent: split them over the host cores
    #pragma omp parallel for schedule(static)
    for (int64_t b = 0; b < n_blocks; b++) {
        u8* blk = data + b * Q4K_BLOCK;
        std::array<u8, Q4K_BLOCK> old;
        memcpy(old.data(), blk, Q4K_BLOCK);
        for (int k = 0; k < 16; k++)                     // 16 columns per k step
            for (int t = 0; t < 2; t++)                  // rows 16t .. 16t+15
                for (int c = 0; c < 16; c++)
                    memcpy(blk + QS + (k * 2 + t) * 128 + c * 8,
                           old.data() + QS + (k * 16 + c) * 16 + t * 8, 8);
        for (int h = 0; h < 2; h++)
            for (int t = 0; t < 2; t++)
                for (int a = 0; a < 4; a++)
                    memcpy(blk + SCALES + ((h * 2 + t) * 4 + a) * 16,
                           old.data() + SCALES + (4 * h + a) * 32 + 16 * t, 16);
    }
}

/// bytes of `rows` rows of a Q4_K matrix with `in_dim` columns
size_t q4k_row_bytes(size_t rows, size_t in_dim) {
    return rows / QXNX_ROW_BLOCK_SIZE * (in_dim / QXNX_COL_BLOCK_SIZE) * Q4K_BLOCK;
}

/// [up rows 0..n | gate rows 0..n | up rows n..2n | gate rows n..2n | ...], n = rows_per_piece,
/// so every proj round holds matching up and gate rows for the GLU
void interleave_up_gate(u8* out, const u8* up, const u8* gate, size_t rows, size_t rows_per_piece, size_t in_dim) {
    const size_t piece = q4k_row_bytes(rows_per_piece, in_dim);
    for (size_t r = 0; r < rows; r += rows_per_piece) {
        memcpy(out, up, piece);    out += piece; up += piece;
        memcpy(out, gate, piece);  out += piece; gate += piece;
    }
}

/// load one tensor and check its size against `bytes` (default: the descriptor's)
buffer<u8> load_checked(Q4NX& q4nx, const std::string& name, size_t bytes) {
    buffer<u8> w;
    q4nx.load_weights(w, name);
    if (w.size() != bytes) {
        throw std::runtime_error("flint_npu: " + name + " is " + std::to_string(w.size()) +
                                 " bytes, expected " + std::to_string(bytes));
    }
    return w;
}
buffer<u8> load_checked(Q4NX& q4nx, weight_desc_t& desc, int layer_idx) {
    return load_checked(q4nx, desc.format_name(layer_idx), desc.get_size());
}

void check_ready(flint_layer_def& L, int layer_idx) {
    for (weight_desc_t* w : L.all()) {
        if (!w->ready()) {
            throw std::runtime_error("flint_npu: weight not loaded: " + w->format_name(layer_idx));
        }
    }
}

}  // namespace

void flint_desc::load_layer(int layer_idx, Q4NX& q4nx, buffer<u8>& proj, buffer<bf16>& rms, buffer<bf16>& rope_rms,
                            std::vector<float>& sinks) {
    flint_layer_def& W = layer_def(layer_idx);
    assert(proj.size() >= W.proj_bytes && rms.size() * sizeof(bf16) >= W.rms_bytes);
    assert(rope_rms.size() >= get_rope_rms_elems());
    u8* p = proj.data();

    // ---- attention: k, v, q back to back (one matrix to the proj engine), then o ----
    {
        assert(W.attn_v.offset == W.attn_k.offset + W.attn_k.get_size());
        assert(W.attn_q.offset == W.attn_v.offset + W.attn_v.get_size());
        for (weight_desc_t* w : {&W.attn_k, &W.attn_v, &W.attn_q}) {
            buffer<u8> src = load_checked(q4nx, *w, layer_idx);
            reorder_cpy(p + w->offset, src.data(), src.size(), D, Q4K_BLOCK);
            w->load();
        }
        buffer<u8> w_o = load_checked(q4nx, W.attn_output, layer_idx);
        reorder_cpy(p + W.attn_output.offset, w_o.data(), w_o.size(), DQ, Q4K_BLOCK);
        W.attn_output.load();
    }

    if (W.is_dense()) {
        // up/gate: 2 * 6144 / 512 = 24 rounds of [up 256 | gate 256]; down in row order
        assert(W.ffn_gate.offset == W.ffn_up.offset + W.ffn_up.get_size());
        buffer<u8> w_up = load_checked(q4nx, W.ffn_up, layer_idx);
        buffer<u8> w_gate = load_checked(q4nx, W.ffn_gate, layer_idx);
        buffer<u8> both(w_up.size() + w_gate.size());
        interleave_up_gate(both.data(), w_up.data(), w_gate.data(), dense_width, DENSE_ROWS_PER_ROUND, D);
        reorder_cpy(p + W.ffn_up.offset, both.data(), both.size(), D, Q4K_BLOCK);
        buffer<u8> w_down = load_checked(q4nx, W.ffn_down, layer_idx);
        reorder_cpy(p + W.ffn_down.offset, w_down.data(), w_down.size(), dense_width, Q4K_BLOCK);
        W.ffn_up.load();
        W.ffn_gate.load();
        W.ffn_down.load();
        // no q4k_relayout_for_mmul: the dense overlay's Q4_K kernel reads the
        // blocks as stored (the prefill gets a relaid copy, make_prefill_proj)
    }
    else {
        // ---- routed experts, as slots (half experts) ----
        // Slot s = 2e + h = [channel 0 stream | channel 1 stream] at s * slot_bytes
        // from the up region's start (the router uses the same offsets: it emits
        // slots 2e, 2e + 1 for expert e). Two slots take exactly one expert's
        // up + gate + down bytes, so the region keeps its size. Each channel
        // stream is that channel's up/gate blocks then its down blocks, in the
        // order the proj cores read them, so the router starts one linear BD per
        // channel per slot.
        //   up/gate: rows h*256 .. h*256+255 of the expert's up and gate; the 4
        //     cores of a column take 4 row blocks per round, with 64-row pieces
        //     cores 0, 1 make up and cores 2, 3 make gate: [up 64 | gate 64]
        //   down: column block h (inputs h*256 ..) of every row block, in row order
        //   channels: reorder_cpy(..., 4) puts the 4 blocks of a group next to
        //     each other; channel 0 feeds cores 0, 1 (the first 2), channel 1 cores 2, 3
        weight_desc_t& d_up = W.ffn_up_exps;
        weight_desc_t& d_gate = W.ffn_gate_exps;
        weight_desc_t& d_down = W.ffn_down_exps;
        assert(d_gate.offset == d_up.offset + d_up.get_size());
        assert(d_down.offset == d_gate.offset + d_gate.get_size());
        const int experts = (int)num_experts;
        const size_t up_per_expert = d_up.get_size() / experts;
        const size_t down_per_expert = d_down.get_size() / experts;
        assert(up_per_expert == q4k_row_bytes(expert_width, D));
        buffer<u8> w_up = load_checked(q4nx, d_up, layer_idx);
        buffer<u8> w_gate = load_checked(q4nx, d_gate, layer_idx);
        buffer<u8> w_down = load_checked(q4nx, d_down, layer_idx);

        const size_t up_per_slot = up_per_expert / 2;          // slot_width rows
        const size_t gate_up_bytes = 2 * up_per_slot;
        const size_t down_per_slot = down_per_expert / 2;      // one column block per row block
        const size_t channel_bytes = slot_bytes / 2;
        assert(gate_up_bytes + down_per_slot == slot_bytes);
        const size_t group = 4 * Q4K_BLOCK;                    // the 4 blocks of one group
        const int down_col_blocks = (int)(expert_width / QXNX_COL_BLOCK_SIZE);
        const int down_row_blocks = (int)(D / QXNX_ROW_BLOCK_SIZE);

        // ch0 takes the first 2 blocks of every group of `src`, ch1 the last 2
        auto split_channels = [&](u8*& ch0, u8*& ch1, const u8* src, size_t bytes) {
            assert(bytes % group == 0);
            for (size_t g = 0; g < bytes; g += group) {
                memcpy(ch0, src + g, group / 2);              ch0 += group / 2;
                memcpy(ch1, src + g + group / 2, group / 2);  ch1 += group / 2;
            }
        };

        // every slot writes its own byte range: run them on all host cores
        #pragma omp parallel
        {
            std::vector<u8> both(gate_up_bytes), gate_up(gate_up_bytes), down_cols(down_per_slot), down(down_per_slot);
            #pragma omp for schedule(static)
            for (int s = 0; s < (int)num_slots; s++) {
                const int e = s / 2, h = s % 2;
                interleave_up_gate(both.data(), w_up.data() + e * up_per_expert + h * up_per_slot,
                                   w_gate.data() + e * up_per_expert + h * up_per_slot,
                                   slot_width, EXPERT_ROWS_PER_ROUND, D);
                reorder_cpy(gate_up.data(), both.data(), gate_up_bytes, D, Q4K_BLOCK, 4);
                const u8* src_down = w_down.data() + e * down_per_expert;
                for (int rb = 0; rb < down_row_blocks; rb++) {
                    memcpy(down_cols.data() + (size_t)rb * Q4K_BLOCK,
                           src_down + ((size_t)rb * down_col_blocks + h) * Q4K_BLOCK, Q4K_BLOCK);
                }
                reorder_cpy(down.data(), down_cols.data(), down_per_slot, slot_width, Q4K_BLOCK, 4);

                u8* ch0 = p + d_up.offset + s * slot_bytes;
                u8* ch1 = ch0 + channel_bytes;
                split_channels(ch0, ch1, gate_up.data(), gate_up_bytes);
                split_channels(ch0, ch1, down.data(), down_per_slot);
                assert(ch0 == p + d_up.offset + s * slot_bytes + channel_bytes);
            }
        }
        d_up.load();
        d_gate.load();
        d_down.load();

        // ---- shared expert: up/gate one proj round = [up 256 | gate 256], down in row order ----
        {
            weight_desc_t& s_up = W.ffn_up_shexp;
            weight_desc_t& s_gate = W.ffn_gate_shexp;
            weight_desc_t& s_down = W.ffn_down_shexp;
            assert(s_gate.offset == s_up.offset + s_up.get_size());
            assert(s_down.offset == s_gate.offset + s_gate.get_size());
            buffer<u8> sw_up = load_checked(q4nx, s_up, layer_idx);
            buffer<u8> sw_gate = load_checked(q4nx, s_gate, layer_idx);
            buffer<u8> sboth(sw_up.size() + sw_gate.size());
            interleave_up_gate(sboth.data(), sw_up.data(), sw_gate.data(), shared_width, SHARED_ROWS_PER_ROUND, D);
            reorder_cpy(p + s_up.offset, sboth.data(), sboth.size(), D, Q4K_BLOCK);
            buffer<u8> sw_down = load_checked(q4nx, s_down, layer_idx);
            reorder_cpy(p + s_down.offset, sw_down.data(), sw_down.size(), shared_width, Q4K_BLOCK);
            s_up.load();
            s_gate.load();
            s_down.load();
        }

        // every proj weight block into the int8-mmul kernel's order (Q4K_INT8_MMUL 1)
        q4k_relayout_for_mmul(p, W.proj_bytes);
    }

    // ---- rms buffer: the two norms (then the router weight) ----
    for (weight_desc_t* w : {&W.input_layer_norm, &W.post_attntion_norm}) {
        buffer<u8> src = load_checked(q4nx, *w, layer_idx);
        memcpy((u8*)rms.data() + w->offset, src.data(), w->get_size());
        w->load();
    }
    if (!W.is_dense()) {
        // Router weight, stored in the exact order the router reads it, so its DMA
        // is two straight reads. model.q4nx holds it as [D][E]; the router takes
        // 32-expert x 256-input blocks, expert-block major, each block input-major
        // with the 32 experts adjacent.
        bf16* dst = (bf16*)((u8*)rms.data() + W.ffn_gate_inp.offset);
        buffer<u8> bytes = load_checked(q4nx, W.ffn_gate_inp, layer_idx);
        const bf16* w_router = (const bf16*)bytes.data();
        for (uint32_t eb = 0; eb < num_experts; eb += ROUTER_ROW_BLOCK) {
            for (uint32_t db = 0; db < D; db += ROUTER_COL_BLOCK) {
                for (uint32_t d = db; d < db + ROUTER_COL_BLOCK; d++) {
                    memcpy(dst, w_router + (size_t)d * num_experts + eb, ROUTER_ROW_BLOCK * sizeof(bf16));
                    dst += ROUTER_ROW_BLOCK;
                }
            }
        }
        W.ffn_gate_inp.load();
    }

    // ---- rope buffer: [cos | sin | q_norm | k_norm | sinks] ----
    // cos 1, sin 0 is the NoPE table; RoPE layers get theirs per position (_set_rope)
    bf16* rr = rope_rms.data();
    for (uint32_t i = 0; i < RoPE_DIM / 2; i++) {
        rr[i] = (bf16)1.0f;
        rr[RoPE_DIM / 2 + i] = (bf16)0.0f;
    }
    {
        buffer<u8> q_norm = load_checked(q4nx, W.attn_q_norm, layer_idx);
        buffer<u8> k_norm = load_checked(q4nx, W.attn_k_norm, layer_idx);
        memcpy(rr + RoPE_DIM, q_norm.data(), DH * sizeof(bf16));
        memcpy(rr + RoPE_DIM + DH, k_norm.data(), DH * sizeof(bf16));
        W.attn_q_norm.load();
        W.attn_k_norm.load();
    }
    // attention CU g (KV head g) reads SINK_LANES lanes: the sinks of its q heads
    // (GQA order, q head = g * group + i), then zero pads
    {
        buffer<u8> s_bytes = load_checked(q4nx, W.attn_sinks, layer_idx);
        sinks.resize(num_heads);
        memcpy(sinks.data(), s_bytes.data(), num_heads * sizeof(float));
        const uint32_t group_size = num_heads / num_kv_heads;
        bf16* lanes = rr + rope_sinks_offset();
        for (uint32_t g = 0; g < num_kv_heads; g++) {
            for (uint32_t i = 0; i < SINK_LANES; i++) {
                lanes[g * SINK_LANES + i] = i < group_size ? (bf16)sinks[g * group_size + i] : (bf16)0.0f;
            }
        }
        W.attn_sinks.load();
    }
    check_ready(W, layer_idx);
}

void flint_desc::make_prefill_proj(buffer<u8>& dst, const buffer<u8>& proj) {
    assert(dst.size() >= dense.proj_bytes && proj.size() >= dense.proj_bytes);
    memcpy(dst.data(), proj.data(), dense.proj_bytes);
    q4k_relayout_for_mmul(dst.data(), dense.proj_bytes);
}

/// lm_head.weight, Q8_0 blocks [scales bf16 (8 groups x 32 rows) | q int8 (256 cols x 32 rows)].
/// A column's weights arrive on two shim channels, one per pair of cores, so each
/// column-round has to be two contiguous halves in DDR rather than one run with all
/// four cores' blocks interleaved: rows r+0/r+1 of the group for the stream that
/// feeds cores 0 and 1, rows r+2/r+3 for the stream that feeds cores 2 and 3. Within
/// a half the order is still k-major, one block per core, because that is exactly one
/// memtile slot. See lm_head_memtile in lm_head_npu_bin/iron/q4k_mm.py.
void flint_desc::load_lm_head(Q4NX& q4nx, buffer<u8>& dst) {
    constexpr int vertical_blocks = 4;
    constexpr int rows_per_stream = vertical_blocks / 2;
    buffer<u8> src;
    q4nx.load_weights(src, "lm_head.weight");
    const int blocks_per_row = D / QXNX_COL_BLOCK_SIZE;
    const int rows = (int)(src.size() / Q80_BLOCK_BYTES / blocks_per_row);
    assert(dst.size() >= (size_t)vocab_size_padded / 32 * blocks_per_row * Q80_BLOCK_BYTES);

    u8* dst_ptr = dst.data();
    for (int r = 0; r < rows; r += vertical_blocks) {
        for (int half = 0; half < 2; half++) {
            for (int c = 0; c < blocks_per_row; c++) {
                for (int i = 0; i < rows_per_stream; i++) {
                    const int row = r + half * rows_per_stream + i;
                    const u8* src_ptr = (row < rows)
                        ? src.data() + (size_t)(row * blocks_per_row + c) * Q80_BLOCK_BYTES
                        : src.data();   // useless padding
                    memcpy(dst_ptr, src_ptr, Q80_BLOCK_BYTES);
                    dst_ptr += Q80_BLOCK_BYTES;
                }
            }
        }
    }
}
