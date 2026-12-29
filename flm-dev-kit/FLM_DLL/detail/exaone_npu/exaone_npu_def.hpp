// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#ifndef __EXAONE_NPU_DEF_HPP__
#define __EXAONE_NPU_DEF_HPP__
#include <cassert>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>
#include "lm_config.hpp"
#include "weight_desc.hpp"
#include "tensor_utils/q4_npu_eXpress.hpp"

/// @brief Weight descriptors of one EXAONE decoder layer. Every layer has the same layout.
/// @note  The projection weights sit in the per-layer buffer in the order K|V|pad|Q, o, up|gate, down, which the
///        decode sequence addresses by byte offset.
struct exaone_layer_weight_def {
    weight_desc_t attn_k;
    weight_desc_t attn_v;
    weight_desc_t attn_pad;     ///< zero rows: the kernel splits the fused row into a 1536-element K|V chunk and Q
    weight_desc_t attn_q;
    weight_desc_t attn_output;
    weight_desc_t ffn_up;
    weight_desc_t ffn_gate;
    weight_desc_t ffn_down;
    weight_desc_t input_layer_norm;
    weight_desc_t post_attention_norm;
};

/// @brief Model dimensions, weight layout and weight loading.
struct exaone_desc {
    /// @brief up and gate are interleaved in the weight buffer, this many output columns at a time
    static constexpr int UP_GATE_OUTDIM_REORDER = 512;
    /// @brief zero output rows between V and Q (see attn_pad)
    static constexpr uint32_t QKV_PAD = 256;

    uint32_t num_hidden_layers = 0;
    uint32_t D = 0;
    uint32_t DH = 0;
    uint32_t DQ = 0;
    uint32_t DK = 0;
    uint32_t DV = 0;
    uint32_t num_heads = 0;
    uint32_t num_kv_heads = 0;
    uint32_t intermediate_size = 0;
    uint32_t vocab_size = 0;
    uint32_t vocab_size_padded = 0;
    /// @brief smallest context this model is willing to run with
    uint32_t min_max_length = 4096;

    exaone_layer_weight_def layer;
    weight_desc_t lm_head;
    weight_desc_t final_norm;

    size_t total_proj_weights_byte_size = 0;
    size_t rms_weights_byte_size = 0;

    /// @brief format of the layer matrices: flm_q80 or flm_q4k (the lm_head is Q8_0 either way)
    flm_dtype_t body = flm_q80;

    exaone_desc() {}

    inline size_t get_kv_cache_size(uint32_t MAX_L) const { return (size_t)MAX_L * (DK + DV); }
    /// @brief bytes one 32 x 256 lm_head block takes in the weight buffer: the Q4_K decode kernel reads it as two
    ///        128-column halves, each padded to a Q4_K block
    inline size_t lm_head_chunk_bytes() const {
        constexpr size_t block = QXNX_ROW_BLOCK_SIZE * QXNX_COL_BLOCK_SIZE;
        return body == flm_q4k ? 2 * get_quantization_byte_size(block, flm_q4k) : get_quantization_byte_size(block, flm_q80);
    }
    inline size_t get_lm_head_w_size() {
        return lm_head.get_size() / get_quantization_byte_size(QXNX_ROW_BLOCK_SIZE * QXNX_COL_BLOCK_SIZE, flm_q80) *
               lm_head_chunk_bytes();
    }
    inline uint32_t get_qkv_offset() const { return layer.attn_k.offset; }
    inline uint32_t get_qkv_out_dim() const { return DK + DV + QKV_PAD + DQ; }

    void build(LM_Config& config, flm_dtype_t body_type) {
        body = body_type;
        num_hidden_layers = config.get("num_hidden_layers");
        D = config.get("hidden_size");
        DH = config.get("head_dim");
        num_heads = config.get("num_attention_heads");
        num_kv_heads = config.get("num_key_value_heads");
        intermediate_size = config.get("intermediate_size");
        vocab_size = config.get("vocab_size");
        DQ = DH * num_heads;
        DK = DH * num_kv_heads;
        DV = DH * num_kv_heads;
        vocab_size_padded = (vocab_size + D - 1) / D * D;
        // the decode kernels are built for these dimensions (FLM_Xclbin/EXAONE3_5/decoding/models/exaone-2.4b*.h)
        if (D != 2560 || DH != 80 || num_heads != 32 || num_kv_heads != 8 || intermediate_size != 7168 || vocab_size_padded != 102400)
            throw std::runtime_error("exaone: unsupported model dimensions");

        lm_head = weight_desc_t(flm_q80, {D, vocab_size_padded}, "lm_head.weight");
        final_norm = weight_desc_t(flm_bf16, {D}, "model.norm.weight");
        lm_head.indp();
        final_norm.indp();

        layer.attn_k = weight_desc_t(body, {D, DK}, "model.layers.%d.self_attn.k_proj.weight");
        layer.attn_v = weight_desc_t(body, {D, DV}, "model.layers.%d.self_attn.v_proj.weight");
        layer.attn_pad = weight_desc_t(body, {D, QKV_PAD}, "");
        layer.attn_q = weight_desc_t(body, {D, DQ}, "model.layers.%d.self_attn.q_proj.weight");
        layer.attn_output = weight_desc_t(body, {DQ, D}, "model.layers.%d.self_attn.o_proj.weight");
        layer.ffn_up = weight_desc_t(body, {D, intermediate_size}, "model.layers.%d.mlp.up_proj.weight");
        layer.ffn_gate = weight_desc_t(body, {D, intermediate_size}, "model.layers.%d.mlp.gate_proj.weight");
        layer.ffn_down = weight_desc_t(body, {intermediate_size, D}, "model.layers.%d.mlp.down_proj.weight");
        layer.input_layer_norm = weight_desc_t(flm_bf16, {D}, "model.layers.%d.input_layernorm.weight");
        layer.post_attention_norm = weight_desc_t(flm_bf16, {D}, "model.layers.%d.post_attention_layernorm.weight");

        weight_container proj;
        proj.add_weight(layer.attn_k);
        proj.add_weight(layer.attn_v);
        proj.add_weight(layer.attn_pad);
        proj.add_weight(layer.attn_q);
        proj.add_weight(layer.attn_output);
        proj.add_weight(layer.ffn_up);
        proj.add_weight(layer.ffn_gate);
        proj.add_weight(layer.ffn_down);
        total_proj_weights_byte_size = proj.get_size();

        weight_container rms;
        rms.add_weight(layer.input_layer_norm);
        rms.add_weight(layer.post_attention_norm);
        rms_weights_byte_size = rms.get_size();
    }

    /// @brief Interleaves the 32-row blocks of a quantized weight in pairs, so that each column of the array
    ///        reads a contiguous descriptor.
    static void reorder_cpy(u8* dst, const u8* src, size_t size, int col, flm_dtype_t dtype) {
        const size_t block = get_quantization_byte_size(QXNX_ROW_BLOCK_SIZE * QXNX_COL_BLOCK_SIZE, dtype);
        const size_t blocks_per_row = col / QXNX_COL_BLOCK_SIZE;
        const size_t row_bytes = block * blocks_per_row;
        const size_t rows = size / row_bytes;
        assert(rows % 2 == 0);
        for (size_t r = 0; r < rows; r += 2)
            for (size_t c = 0; c < blocks_per_row; c++)
                for (size_t i = 0; i < 2; i++, dst += block)
                    std::memcpy(dst, src + (r + i) * row_bytes + c * block, block);
    }

    /// @brief load `w` of one layer from the model file, checking its size against the descriptor
    static buffer<u8> fetch(Q4NX& q4nx, weight_desc_t& w, int layer_idx) {
        buffer<u8> data;
        const std::string name = w.format_name(layer_idx);
        q4nx.load_weights(data, name);
        if (data.size() != w.get_size())
            throw std::runtime_error("exaone: unexpected size of " + name);
        return data;
    }

    void load_layer_weights(int layer_idx, Q4NX& q4nx, buffer<u8>& proj_weights, buffer<bf16>& rms_weights) {
        u8* base = proj_weights.data();
        for (weight_desc_t* w : {&layer.attn_k, &layer.attn_v, &layer.attn_q, &layer.attn_output, &layer.ffn_down}) {
            buffer<u8> data = fetch(q4nx, *w, layer_idx);
            reorder_cpy(base + w->offset, data.data(), data.size(), w->shape[0], w->dtype);
        }
        std::memset(base + layer.attn_pad.offset, 0, layer.attn_pad.get_size());

        // up and gate, one UP_GATE_OUTDIM_REORDER-column slice at a time: up first, the kernel activates the second half
        {
            buffer<u8> up = fetch(q4nx, layer.ffn_up, layer_idx);
            buffer<u8> gate = fetch(q4nx, layer.ffn_gate, layer_idx);
            const int slices = intermediate_size / UP_GATE_OUTDIM_REORDER;
            const size_t slice = layer.ffn_up.get_size() / slices;
            u8* dst = base + layer.ffn_up.offset;
            for (int i = 0; i < slices; i++) {
                reorder_cpy(dst, up.data() + i * slice, slice, D, layer.ffn_up.dtype);
                dst += slice;
                reorder_cpy(dst, gate.data() + i * slice, slice, D, layer.ffn_gate.dtype);
                dst += slice;
            }
        }

        u8* rms = (u8*)rms_weights.data();
        for (weight_desc_t* w : {&layer.input_layer_norm, &layer.post_attention_norm}) {
            buffer<u8> data = fetch(q4nx, *w, layer_idx);
            std::memcpy(rms + w->offset, data.data(), data.size());
        }

        proj_weights.sync_to_device();
        rms_weights.sync_to_device();
    }

    void load_head_weights(Q4NX& q4nx, buffer<u8>& lm_head_weights, buffer<bf16>& final_rms_weight) {
        q4nx.load_weights(final_rms_weight, final_norm.name);
        final_rms_weight.sync_to_device();
        buffer<u8> data = fetch(q4nx, lm_head, 0);
        if (body == flm_q4k) {
            const std::vector<u8> halves = expand_lm_head_halves(data.data(), data.size());
            reorder_cpy(lm_head_weights.data(), halves.data(), halves.size(), 2 * D, flm_q4k);
        }
        else {
            reorder_cpy(lm_head_weights.data(), data.data(), data.size(), D, lm_head.dtype);
        }
        lm_head_weights.sync_to_device();
    }

    /// @brief each Q8_0 block (bf16 scales[32][8], int8 [256 columns][32]) as two blocks of 128 columns, each padded to
    ///        a Q4_K block (q80_half_block_t of the decode kernel)
    static std::vector<u8> expand_lm_head_halves(const u8* src, size_t size) {
        constexpr size_t block = QXNX_ROW_BLOCK_SIZE * QXNX_COL_BLOCK_SIZE;
        const size_t chunk = get_quantization_byte_size(block, flm_q80);
        const size_t padded = get_quantization_byte_size(block, flm_q4k);
        constexpr size_t scale_bytes = 32 * 8 * sizeof(bf16);
        const size_t half_q = (chunk - scale_bytes) / 2;
        const size_t chunks = size / chunk;
        std::vector<u8> out(chunks * 2 * padded, 0);
        for (size_t i = 0; i < chunks; i++) {
            for (size_t half = 0; half < 2; half++) {
                const u8* s = src + i * chunk;
                u8* d = out.data() + (2 * i + half) * padded;
                std::memcpy(d, s + half * scale_bytes / 2, scale_bytes / 2);
                std::memcpy(d + scale_bytes / 2, s + scale_bytes + half * half_q, half_q);
            }
        }
        return out;
    }
};

#endif
