// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file muse_glimmer_model_def.cpp
/// \brief weight loaders for Muse-Glimmer-1.5-30B (text)
/// \note A Q4_K tensor in model.q4nx is row blocks of 32 rows, each row block's
///       256-column blocks back to back, so "rows a..b" of a tensor is one
///       contiguous byte range. Every block stays in that (plain) order: the decode
///       overlay and the prefill overlay both read it as stored.
#include <omp.h>
#include "muse_glimmer_model_def.hpp"

namespace {

constexpr size_t Q4K_BLOCK = muse_glimmer_desc::Q4K_BLOCK_BYTES;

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

/// bytes of `rows` rows of a Q4_K matrix with `in_dim` columns
size_t q4k_row_bytes(size_t rows, size_t in_dim) {
    return rows / QXNX_ROW_BLOCK_SIZE * (in_dim / QXNX_COL_BLOCK_SIZE) * Q4K_BLOCK;
}

/// lm_head.xclbin (FLM_Xclbin/MuseGlimmer/lm_head_npu_bin) order: bands of four
/// 32-row block rows, one band per column and round; each half of a band (cores
/// 0-1, cores 2-3) has its own shim channel, so a half's blocks sit back to back,
/// its two rows interleaved block by block.
void lm_head_npu_layout(u8* dst, const u8* src, size_t src_bytes, int col) {
    constexpr int BAND = 4, PAIR = BAND / 2;
    const int blocks_per_row = col / QXNX_COL_BLOCK_SIZE;
    const int rows = (int)(src_bytes / Q4K_BLOCK / blocks_per_row);
    assert(rows % BAND == 0);
    u8* d = dst;
    for (int r = 0; r < rows; r += BAND) {
        for (int half = 0; half < 2; half++) {
            for (int c = 0; c < blocks_per_row; c++) {
                for (int i = 0; i < PAIR; i++) {
                    const int row = r + half * PAIR + i;
                    memcpy(d, src + ((size_t)row * blocks_per_row + c) * Q4K_BLOCK, Q4K_BLOCK);
                    d += Q4K_BLOCK;
                }
            }
        }
    }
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

/// load one tensor and check its size against `bytes`
buffer<u8> load_checked(Q4NX& q4nx, const std::string& name, size_t bytes) {
    buffer<u8> w;
    q4nx.load_weights(w, name);
    if (w.size() != bytes) {
        throw std::runtime_error("muse_glimmer_npu: " + name + " is " + std::to_string(w.size()) +
                                 " bytes, expected " + std::to_string(bytes));
    }
    return w;
}

/// an fp32 vector of n values from model.q4nx as bf16
void load_f32_as_bf16(Q4NX& q4nx, const std::string& name, bf16* dst, size_t n) {
    buffer<u8> src = load_checked(q4nx, name, n * sizeof(float));
    const float* f = reinterpret_cast<const float*>(src.data());
    for (size_t i = 0; i < n; i++) dst[i] = (bf16)f[i];
}

void check_ready(muse_glimmer_layer_def& L, int layer_idx) {
    for (weight_desc_t* w : L.all()) {
        if (!w->ready()) {
            throw std::runtime_error("muse_glimmer_npu: weight not loaded: " + w->format_name(layer_idx));
        }
    }
}

}  // namespace

void muse_glimmer_desc::load_layer(int layer_idx, Q4NX& q4nx, buffer<u8>& proj, buffer<bf16>& rms, buffer<bf16>& rope_rms) {
    muse_glimmer_layer_def& W = layer;
    assert(proj.size() >= W.proj_bytes && rms.size() * sizeof(bf16) >= W.rms_bytes);
    assert(rope_rms.size() >= get_rope_rms_elems());
    u8* p = proj.data();

    // ---- attention: k, v (each checkpoint head twice), q, gate back to back, then o ----
    {
        assert(W.attn_v.offset == W.attn_k.offset + W.attn_k.get_size());
        assert(W.attn_q.offset == W.attn_v.offset + W.attn_v.get_size());
        assert(W.attn_gate.offset == W.attn_q.offset + W.attn_q.get_size());
        const uint32_t dup = num_kv_heads / ckpt_kv_heads;
        const size_t head_bytes = q4k_row_bytes(DH, D);
        for (weight_desc_t* w : {&W.attn_k, &W.attn_v}) {
            buffer<u8> src = load_checked(q4nx, w->format_name(layer_idx), head_bytes * ckpt_kv_heads);
            buffer<u8> wide(w->get_size());
            for (uint32_t h = 0; h < num_kv_heads; h++) {
                memcpy(wide.data() + h * head_bytes, src.data() + (h / dup) * head_bytes, head_bytes);
            }
            reorder_cpy(p + w->offset, wide.data(), wide.size(), D, Q4K_BLOCK);
            w->load();
        }
        for (weight_desc_t* w : {&W.attn_q, &W.attn_gate}) {
            buffer<u8> src = load_checked(q4nx, w->format_name(layer_idx), w->get_size());
            reorder_cpy(p + w->offset, src.data(), src.size(), D, Q4K_BLOCK);
            w->load();
        }
        buffer<u8> w_o = load_checked(q4nx, W.attn_output.format_name(layer_idx), W.attn_output.get_size());
        reorder_cpy(p + W.attn_output.offset, w_o.data(), w_o.size(), DQ, Q4K_BLOCK);
        W.attn_output.load();
    }

    // ---- MLP: up/gate in [up SLAB | gate SLAB] rounds, down in row order ----
    {
        assert(W.ffn_gate.offset == W.ffn_up.offset + W.ffn_up.get_size());
        buffer<u8> w_up = load_checked(q4nx, W.ffn_up.format_name(layer_idx), W.ffn_up.get_size());
        buffer<u8> w_gate = load_checked(q4nx, W.ffn_gate.format_name(layer_idx), W.ffn_gate.get_size());
        buffer<u8> both(w_up.size() + w_gate.size());
        interleave_up_gate(both.data(), w_up.data(), w_gate.data(), ffn_width, UP_GATE_SLAB, D);
        reorder_cpy(p + W.ffn_up.offset, both.data(), both.size(), D, Q4K_BLOCK);
        buffer<u8> w_down = load_checked(q4nx, W.ffn_down.format_name(layer_idx), W.ffn_down.get_size());
        reorder_cpy(p + W.ffn_down.offset, w_down.data(), w_down.size(), ffn_width, Q4K_BLOCK);
        W.ffn_up.load();
        W.ffn_gate.load();
        W.ffn_down.load();
    }

    // ---- rms buffer: the four norms, used as stored (already 1 + w) ----
    for (weight_desc_t* w : W.rms_all()) {
        load_f32_as_bf16(q4nx, w->format_name(layer_idx), (bf16*)((u8*)rms.data() + w->offset), D);
        w->load();
    }

    // ---- rope buffer: [cos | sin | q_norm | k_norm] ----
    // cos 1, sin 0 is the NoPE table; RoPE layers get theirs per position (_set_rope)
    bf16* rr = rope_rms.data();
    for (uint32_t i = 0; i < RoPE_DIM / 2; i++) {
        rr[i] = (bf16)1.0f;
        rr[RoPE_DIM / 2 + i] = (bf16)0.0f;
    }
    load_f32_as_bf16(q4nx, W.attn_q_norm.format_name(layer_idx), rr + RoPE_DIM, DH);
    load_f32_as_bf16(q4nx, W.attn_k_norm.format_name(layer_idx), rr + RoPE_DIM + DH, DH);
    W.attn_q_norm.load();
    W.attn_k_norm.load();
    check_ready(W, layer_idx);
}

/// lm_head.weight, Q4_K, in the proj order (row blocks in pairs); the padding rows
/// repeat real ones and are never read back (logits_valid stops at vocab_size)
void muse_glimmer_desc::load_lm_head(Q4NX& q4nx, buffer<u8>& dst, bool npu_layout) {
    assert(dst.size() >= get_lm_head_w_size());
    buffer<u8> src = load_checked(q4nx, "lm_head.weight", q4k_row_bytes(vocab_size, D));
    buffer<u8> padded(get_lm_head_w_size());
    memcpy(padded.data(), src.data(), src.size());
    memset(padded.data() + src.size(), 0, padded.size() - src.size());
    if (npu_layout) lm_head_npu_layout(dst.data(), padded.data(), padded.size(), D);
    else reorder_cpy(dst.data(), padded.data(), padded.size(), D, Q4K_BLOCK);
}

void muse_glimmer_desc::load_final_norm(Q4NX& q4nx, bf16* dst) {
    load_f32_as_bf16(q4nx, "model.norm.weight", dst, D);
}
