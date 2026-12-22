// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#ifndef __SWEEP_NEXT_EDIT_MODEL_DEF_HPP__
#define __SWEEP_NEXT_EDIT_MODEL_DEF_HPP__
#include <memory>
#include <cmath>
#include <stdexcept>
#include "lm_config.hpp"
#include "weight_desc.hpp"
#include "modules/mha.hpp"
#include "tensor_utils/q4_npu_eXpress.hpp"

/// @brief Weight descriptors of one sweep_next_edit decoder layer.
/// @note  The declaration order in all() mirrors the physical layout inside the
///        per-layer proj_weights buffer, which the dequant sequences index by
///        absolute byte offset. Do not reorder.
struct sweep_next_edit_layer_weight_def {
    weight_desc_t attn_q;
    weight_desc_t attn_k;
    weight_desc_t attn_v;
    weight_desc_t attn_output;
    weight_desc_t ffn_up;
    weight_desc_t ffn_gate;
    weight_desc_t ffn_down;
    weight_desc_t input_layer_norm;
    weight_desc_t post_attntion_norm;
    /// @brief per-token part of the rope buffer: cos/sin (DH), then k_shift (DK);
    ///        neither has a name, the host writes both every token.
    weight_desc_t rope_cache;
    weight_desc_t k_shift;
    weight_desc_t attn_q_bias;
    weight_desc_t attn_v_bias;
    /// @brief bk is not on the device: it only feeds k_shift (see the engine README)
    weight_desc_t attn_k_bias;

    std::vector<weight_desc_t*> all() {
        return {
            &attn_q, &attn_k, &attn_v, &attn_output,
            &ffn_up, &ffn_gate, &ffn_down,
            &input_layer_norm, &post_attntion_norm,
            &rope_cache, &k_shift, &attn_q_bias, &attn_v_bias
        };
    }
};

/// @brief Owns the weight-shape definition for the sweep_next_edit model: the model
///        dimensions derived from LM_Config, the per-layer weight descriptors,
///        the aggregated buffer byte sizes, and the weight loading/reordering.
struct sweep_next_edit_desc {
    /// @brief rope frequencies, from rope_theta and head_dim
    std::vector<f32> inv_freq;
    /// @brief per layer: the k projection bias, in fp32 (k_shift is made from it each token)
    std::vector<std::vector<f32>> k_bias;

    /// @brief up and gate are interleaved in the weight buffer, one slice of
    ///        this many output columns at a time.
    static constexpr int UP_GATE_OUTDIM_REORDER = 512;

    /// @brief rms epsilon of the layer norms
    f32 rms_eps = 1e-6f;

    // dimensions derived from config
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

    /// @brief prefill attention kernel: mha_d128_q3 (1.5B) or mha_d64_q4 (0.5B)
    mha_type_t mha_type = mha_d128_q3;
    /// @brief RTP addresses of the decode layer.xclbin of this size (its rtp_addresses.txt)
    uint32_t rtp_rms_addr = 0;
    uint32_t rtp_proj_addr = 0;
    uint32_t rtp_qk_addr = 0;
    uint32_t rtp_kv_addr = 0;
    /// @brief RTP addresses of the check layer of the same build (check_switches/build.sh checks both)
    uint32_t check_rtp_qk_addr = 0;
    uint32_t check_rtp_proj_addr = 0;
    /// @brief time of one check window (incl. host work) in decode steps at context 1K, 2K, 4K, 7.4K, 16K, 32K
    ///        (measured on Krackan Point): a window pays only when it keeps more tokens than this
    std::vector<f32> check_cost_ctx = {1024, 2048, 4096, 7400, 16384, 32768};
    std::vector<f32> check_cost;
    /// @brief smallest context this model is willing to run with.
    uint32_t min_max_length = 4096;
    /// @brief rope buffer length in bf16: cos/sin, k_shift, bq, bv
    uint32_t rope_buffer_len = 0;
    /// @brief the part of the rope buffer rewritten every token: cos/sin and k_shift
    uint32_t rope_token_len = 0;

    // per-layer weight descriptors
    std::vector<std::unique_ptr<sweep_next_edit_layer_weight_def>> weight_desc;
    weight_desc_t lm_head;
    weight_desc_t final_norm;

    // aggregated buffer byte sizes (one representative layer)
    size_t total_proj_weights_byte_size = 0;
    size_t rms_weights_byte_size = 0;
    size_t rope_rms_weights_byte_size = 0;

    sweep_next_edit_desc() {}
    sweep_next_edit_desc(LM_Config config) { build(config); }

    inline size_t get_kv_cache_size(uint32_t MAX_L) const { return (size_t)MAX_L * (DK + DV); }

    /// @brief check_cost at context L, linear between the measured points, flat outside them
    inline f32 check_cost_at(int L) const {
        if (L <= check_cost_ctx.front()) return check_cost.front();
        for (size_t i = 1; i < check_cost_ctx.size(); i++) {
            if (L <= check_cost_ctx[i]) {
                const f32 t = (L - check_cost_ctx[i - 1]) / (check_cost_ctx[i] - check_cost_ctx[i - 1]);
                return check_cost[i - 1] + t * (check_cost[i] - check_cost[i - 1]);
            }
        }
        return check_cost.back();
    }
    inline size_t get_lm_head_w_size() { return lm_head.get_size(); }

    inline uint32_t get_attn_q_offset() { return weight_desc[0]->attn_q.offset; }
    inline uint32_t get_attn_k_offset() { return weight_desc[0]->attn_k.offset; }
    inline uint32_t get_attn_v_offset() { return weight_desc[0]->attn_v.offset; }
    inline uint32_t get_attn_o_offset() { return weight_desc[0]->attn_output.offset; }
    inline uint32_t get_upgate_offset() { return weight_desc[0]->ffn_up.offset; }
    inline uint32_t get_down_offset()   { return weight_desc[0]->ffn_down.offset; }

    /// @brief byte offset of the kvq band, which the dequant kernel treats as one
    ///        contiguous [D, DK + DV + DQ] matrix. o is dequantized separately.
    inline uint32_t get_qkv_offset() { return get_attn_k_offset(); }
    inline uint32_t get_qkv_out_dim() { return DK + DV + DQ; }

    inline void build(LM_Config& config) {
        num_hidden_layers = config.get("num_hidden_layers");
        D = config.get("hidden_size");
        DH = config.get("head_dim");
        num_heads = config.get("num_attention_heads");
        num_kv_heads = config.get("num_key_value_heads");
        DQ = DH * num_heads;
        DK = DH * num_kv_heads;
        DV = DH * num_kv_heads;
        intermediate_size = config.get("intermediate_size");
        vocab_size = config.get("vocab_size");
        vocab_size_padded = (vocab_size + D - 1) / D * D;
        rms_eps = config.get<f32>("rms_norm_eps", 1e-6f);
        const f32 rope_theta = config.get<f32>("rope_theta", 1000000.0f);

        // the layer.xclbin builds of FLM_Xclbin/Sweep_Next_Edit/decoding, one MODEL_TYPE per size
        if (D == 1536 && DH == 128 && num_heads == 12 && num_kv_heads == 4 && intermediate_size == 9216) {
            mha_type = mha_d128_q3;
            rtp_rms_addr = 52224;
            rtp_proj_addr = 49664;
            rtp_qk_addr = 5120;
            rtp_kv_addr = 33536;
            check_rtp_qk_addr = 10240;
            check_rtp_proj_addr = 37376;
            check_cost = {1.85f, 1.90f, 2.11f, 2.35f, 2.75f, 3.13f};
        } else if (D == 1024 && DH == 64 && num_heads == 16 && num_kv_heads == 4 && intermediate_size == 5120) {
            mha_type = mha_d64_q4;
            rtp_rms_addr = 51200;
            rtp_proj_addr = 49664;
            rtp_qk_addr = 3072;
            rtp_kv_addr = 33280;
            check_rtp_qk_addr = 7168;
            check_rtp_proj_addr = 37376;
            check_cost = {2.07f, 2.21f, 2.48f, 2.91f, 3.53f, 4.09f};
        } else {
            throw std::runtime_error("sweep_next_edit_npu: no kernels for this shape (hidden_size " + std::to_string(D) + ")");
        }

        inv_freq.resize(DH / 2);
        for (uint32_t i = 0; i < DH / 2; i++) {
            inv_freq[i] = 1.0f / std::pow(rope_theta, (f32)(2 * i) / (f32)DH);
        }
        rope_token_len = DH + DK;
        rope_buffer_len = DH + DK + DQ + DV;
        k_bias.assign(num_hidden_layers, std::vector<f32>(DK, 0.0f));

        DEBUG_BLOCK(1,
        std::cout << "================= sweep_next_edit_desc =================" << std::endl;
        std::cout << std::left << std::setw(28) << "num_hidden_layers" << " = " << num_hidden_layers << std::endl;
        std::cout << std::left << std::setw(28) << "D (hidden_size)"   << " = " << D << std::endl;
        std::cout << std::left << std::setw(28) << "DH (head_dim)"     << " = " << DH << std::endl;
        std::cout << std::left << std::setw(28) << "DQ"                << " = " << DQ << std::endl;
        std::cout << std::left << std::setw(28) << "DK"                << " = " << DK << std::endl;
        std::cout << std::left << std::setw(28) << "DV"                << " = " << DV << std::endl;
        std::cout << std::left << std::setw(28) << "num_heads"         << " = " << num_heads << std::endl;
        std::cout << std::left << std::setw(28) << "num_kv_heads"      << " = " << num_kv_heads << std::endl;
        std::cout << std::left << std::setw(28) << "intermediate_size" << " = " << intermediate_size << std::endl;
        std::cout << std::left << std::setw(28) << "vocab_size"        << " = " << vocab_size << std::endl;
        std::cout << std::left << std::setw(28) << "vocab_size_padded" << " = " << vocab_size_padded << std::endl;
        std::cout << std::left << std::setw(28) << "rms_norm_eps"      << " = " << rms_eps << std::endl;
        std::cout << std::left << std::setw(28) << "rope_theta"        << " = " << rope_theta << std::endl;
        std::cout << "==============================================" << std::endl;
        )

        lm_head = weight_desc_t(flm_q80, {D, vocab_size_padded}, "lm_head.weight");
        final_norm = weight_desc_t(flm_bf16, {D}, "model.norm.weight");
        // both own their buffer outright, so their offset is trivially 0
        lm_head.indp();
        final_norm.indp();

        weight_desc.resize(num_hidden_layers);

        weight_container proj_weights_helper;
        weight_container rms_weights_helper;
        weight_container rope_rms_weights_helper;
        bool is_helper_initialized = false;

        for (size_t i = 0; i < num_hidden_layers; i++) {
            auto layer = std::make_unique<sweep_next_edit_layer_weight_def>();
            layer->attn_q = weight_desc_t(flm_q80, {D, DQ}, "model.layers.%d.self_attn.q_proj.weight");
            layer->attn_k = weight_desc_t(flm_q80, {D, DK}, "model.layers.%d.self_attn.k_proj.weight");
            layer->attn_v = weight_desc_t(flm_q80, {D, DV}, "model.layers.%d.self_attn.v_proj.weight");
            layer->attn_output = weight_desc_t(flm_q80, {DQ, D}, "model.layers.%d.self_attn.o_proj.weight");
            layer->ffn_up = weight_desc_t(flm_q80, {D, intermediate_size}, "model.layers.%d.mlp.up_proj.weight");
            layer->ffn_gate = weight_desc_t(flm_q80, {D, intermediate_size}, "model.layers.%d.mlp.gate_proj.weight");
            layer->ffn_down = weight_desc_t(flm_q80, {intermediate_size, D}, "model.layers.%d.mlp.down_proj.weight");
            layer->input_layer_norm = weight_desc_t(flm_bf16, {D}, "model.layers.%d.input_layernorm.weight");
            layer->post_attntion_norm = weight_desc_t(flm_bf16, {D}, "model.layers.%d.post_attention_layernorm.weight");
            layer->rope_cache = weight_desc_t(flm_bf16, {DH}, "");
            layer->k_shift = weight_desc_t(flm_bf16, {DK}, "");
            layer->attn_q_bias = weight_desc_t(flm_bf16, {DQ}, "model.layers.%d.self_attn.q_proj.bias");
            layer->attn_v_bias = weight_desc_t(flm_bf16, {DV}, "model.layers.%d.self_attn.v_proj.bias");
            layer->attn_k_bias = weight_desc_t(flm_bf16, {DK}, "model.layers.%d.self_attn.k_proj.bias");

            if (!is_helper_initialized) {
                // The add order fixes the byte offsets: the dequant kernels read
                // q/k/v as one contiguous band, then o, then up|gate, then down.
                // K and V come before Q so the decode layer streams the KV half
                // of the fused projection to the RoPE tile first: the kv cache
                // write then overlaps the (much larger) Q projection instead of
                // waiting behind it. See sweep_next_edit_npu_sequence::_receive_kv_cache
                // and FLM_Xclbin/generic_decoding_layer/kernels/rope.cc.
                proj_weights_helper.add_weight(layer->attn_k);
                proj_weights_helper.add_weight(layer->attn_v);
                proj_weights_helper.add_weight(layer->attn_q);
                proj_weights_helper.add_weight(layer->attn_output);
                proj_weights_helper.add_weight(layer->ffn_up);
                proj_weights_helper.add_weight(layer->ffn_gate);
                proj_weights_helper.add_weight(layer->ffn_down);

                rms_weights_helper.add_weight(layer->input_layer_norm);
                rms_weights_helper.add_weight(layer->post_attntion_norm);

                // FLM_Xclbin/Sweep_Next_Edit/decoding/kernels/rope.cc reads [cos|sin][k_shift][bq][bv]
                rope_rms_weights_helper.add_weight(layer->rope_cache);
                rope_rms_weights_helper.add_weight(layer->k_shift);
                rope_rms_weights_helper.add_weight(layer->attn_q_bias);
                rope_rms_weights_helper.add_weight(layer->attn_v_bias);

                is_helper_initialized = true;
            }
            else {
                // every layer shares one layout; copy the offsets of layer 0
                auto& ref = *weight_desc[0];
                auto ref_all = ref.all();
                auto cur_all = layer->all();
                for (size_t w = 0; w < cur_all.size(); w++) {
                    cur_all[w]->offset = ref_all[w]->offset;
                    cur_all[w]->added = ref_all[w]->added;
                }
            }
            weight_desc[i] = std::move(layer);
        }

        total_proj_weights_byte_size = proj_weights_helper.get_size();
        rms_weights_byte_size = rms_weights_helper.get_size();
        rope_rms_weights_byte_size = rope_rms_weights_helper.get_size();
    }

    /// @brief Interleaves rows of a quantized weight in groups of `vertical_blocks`
    ///        so that each column of the xclbin reads a contiguous descriptor.
    void reorder_cpy(u8* dst, buffer<u8>& src, const int col, flm_dtype_t dtype, const int vertical_blocks = 2) {
        assert(is_quantize(dtype));
        const int a_block_size = get_quantization_byte_size(QXNX_ROW_BLOCK_SIZE * QXNX_COL_BLOCK_SIZE, dtype);

        const int blocks_per_row = col / QXNX_COL_BLOCK_SIZE;
        const int rows = src.size() / a_block_size / blocks_per_row;

        u8* dst_ptr = dst;
        std::vector<u8*> src_ptr(vertical_blocks);
        for (int i = 0; i < vertical_blocks; i++) {
            src_ptr[i] = src.data() + i * a_block_size * blocks_per_row;
        }
        for (int r = 0; r < rows; r += vertical_blocks) {
            for (int c = 0; c < blocks_per_row; c++) {
                for (int i = 0; i < vertical_blocks; i++) {
                    memcpy(dst_ptr, src_ptr[i], a_block_size);
                    dst_ptr += a_block_size;
                    src_ptr[i] += a_block_size;
                }
            }
            for (int i = 0; i < vertical_blocks; i++) {
                src_ptr[i] += (vertical_blocks - 1) * a_block_size * blocks_per_row;
                if (src_ptr[i] + a_block_size * blocks_per_row > src.end()) {
                    src_ptr[i] = src.data(); // useless padding
                }
            }
        }
    }

    /// @brief Loads one decoder layer into its device buffers.
    void load_layer_weights(int layer_idx, Q4NX& q4nx, buffer<u8>& proj_weights,
                            buffer<bf16>& rms_weights, buffer<bf16>& rope_rms_weights) {
        sweep_next_edit_layer_weight_def& _weight_desc = *this->weight_desc[layer_idx];
        u8* w_ptr_begin = proj_weights.data();
        {
            LOG_VERBOSE(1, "Loading qkv weights");
            weight_desc_t& desc_q = _weight_desc.attn_q;
            weight_desc_t& desc_k = _weight_desc.attn_k;
            weight_desc_t& desc_v = _weight_desc.attn_v;
            buffer<u8> w_q;
            buffer<u8> w_k;
            buffer<u8> w_v;
            q4nx.load_weights(w_q, desc_q.format_name(layer_idx));
            q4nx.load_weights(w_k, desc_k.format_name(layer_idx));
            q4nx.load_weights(w_v, desc_v.format_name(layer_idx));
            LOG_VERBOSE(1, "Copying qkv weights to buffer");
            // each matrix goes to its own descriptor offset -- the band is
            // packed K|V|Q, not Q|K|V
            reorder_cpy(w_ptr_begin + desc_k.offset, w_k, desc_k.shape[0], desc_k.dtype);
            reorder_cpy(w_ptr_begin + desc_v.offset, w_v, desc_v.shape[0], desc_v.dtype);
            reorder_cpy(w_ptr_begin + desc_q.offset, w_q, desc_q.shape[0], desc_q.dtype);
            desc_q.load();
            desc_k.load();
            desc_v.load();
        }
        // read o weights
        {
            LOG_VERBOSE(1, "Loading o weights");
            weight_desc_t& desc = _weight_desc.attn_output;
            u8* w_ptr = w_ptr_begin + desc.offset;
            buffer<u8> w_o;
            q4nx.load_weights(w_o, desc.format_name(layer_idx));
            reorder_cpy(w_ptr, w_o, desc.shape[0], desc.dtype);
            desc.load();
        }
        // read up/gate weights, interleaved one 512-column slice at a time
        {
            LOG_VERBOSE(1, "Loading shared up/gate weights");
            weight_desc_t& desc_up = _weight_desc.ffn_up;
            weight_desc_t& desc_gate = _weight_desc.ffn_gate;
            u8* w_ptr = w_ptr_begin + desc_up.offset;
            buffer<u8> w_up;
            buffer<u8> w_gate;
            q4nx.load_weights(w_up, desc_up.format_name(layer_idx));
            q4nx.load_weights(w_gate, desc_gate.format_name(layer_idx));

            assert(desc_up.shape[1] % UP_GATE_OUTDIM_REORDER == 0);
            assert(desc_gate.shape[1] % UP_GATE_OUTDIM_REORDER == 0);

            int slices = desc_up.shape[1] / UP_GATE_OUTDIM_REORDER;
            size_t slice_size = desc_up.get_size() / slices;
            for (int i = 0; i < slices; i++) {
                buffer<u8> up_slice = buffer<u8>(w_up.data() + i * slice_size, slice_size);
                buffer<u8> gate_slice = buffer<u8>(w_gate.data() + i * slice_size, slice_size);
                reorder_cpy(w_ptr, up_slice, desc_up.shape[0], desc_up.dtype);
                w_ptr += slice_size;
                reorder_cpy(w_ptr, gate_slice, desc_gate.shape[0], desc_gate.dtype);
                w_ptr += slice_size;
            }
            desc_up.load();
            desc_gate.load();
        }
        // read down weights
        {
            LOG_VERBOSE(1, "Loading down weights");
            weight_desc_t& desc = _weight_desc.ffn_down;
            u8* w_ptr = w_ptr_begin + desc.offset;
            buffer<u8> w_down;
            q4nx.load_weights(w_down, desc.format_name(layer_idx));
            assert(w_ptr + desc.get_size() <= proj_weights.end());
            reorder_cpy(w_ptr, w_down, desc.shape[0], desc.dtype);
            desc.load();
        }
        // read rms weights
        {
            LOG_VERBOSE(1, "Loading rms weights");
            weight_desc_t& desc_pre = _weight_desc.input_layer_norm;
            weight_desc_t& desc_post = _weight_desc.post_attntion_norm;
            buffer<bf16> w_rms_pre;
            buffer<bf16> w_rms_post;

            u8* rms_weights_begin = (u8*)rms_weights.data();
            q4nx.load_weights(w_rms_pre, desc_pre.format_name(layer_idx));
            q4nx.load_weights(w_rms_post, desc_post.format_name(layer_idx));

            memcpy(rms_weights_begin + desc_pre.offset, w_rms_pre.data(), desc_pre.get_size());
            memcpy(rms_weights_begin + desc_post.offset, w_rms_post.data(), desc_post.get_size());
            desc_pre.load();
            desc_post.load();
        }
        // q/v biases live behind the per-token part of the rope buffer; bk stays on the host
        {
            LOG_VERBOSE(1, "Loading qkv bias");
            weight_desc_t& desc_bq = _weight_desc.attn_q_bias;
            weight_desc_t& desc_bv = _weight_desc.attn_v_bias;
            weight_desc_t& desc_bk = _weight_desc.attn_k_bias;
            buffer<bf16> b_q;
            buffer<bf16> b_v;
            buffer<bf16> b_k;

            u8* rope_rms_begin = (u8*)rope_rms_weights.data();
            q4nx.load_weights(b_q, desc_bq.format_name(layer_idx));
            q4nx.load_weights(b_v, desc_bv.format_name(layer_idx));
            q4nx.load_weights(b_k, desc_bk.format_name(layer_idx));
            assert(b_q.size() == DQ && b_v.size() == DV && b_k.size() == DK);

            memcpy(rope_rms_begin + desc_bq.offset, b_q.data(), desc_bq.get_size());
            memcpy(rope_rms_begin + desc_bv.offset, b_v.data(), desc_bv.get_size());
            for (uint32_t i = 0; i < DK; i++) {
                k_bias[layer_idx][i] = (f32)b_k[i];
            }
            desc_bq.load();
            desc_bv.load();
            desc_bk.load();
        }

        proj_weights.sync_to_device();
        rms_weights.sync_to_device();
        rope_rms_weights.sync_to_device();
    }

    /// @brief Writes the per-token part of one layer's rope buffer: cos/sin of position idx, then
    ///        k_shift = RoPE_idx(bk) - bk in fp32. The K cache then holds RoPE(k + bk) - bk.
    void fill_rope_token(bf16* dst, int layer_idx, int idx) const {
        const std::vector<f32>& bk = k_bias[layer_idx];
        for (uint32_t i = 0; i < DH / 2; i++) {
            const double angle = (double)inv_freq[i] * idx;
            dst[i] = (bf16)(f32)std::cos(angle);
            dst[i + DH / 2] = (bf16)(f32)std::sin(angle);
        }
        bf16* shift = dst + DH;
        for (uint32_t h = 0; h < num_kv_heads; h++) {
            const f32* a = bk.data() + h * DH;
            const f32* b = a + DH / 2;
            for (uint32_t i = 0; i < DH / 2; i++) {
                const double angle = (double)inv_freq[i] * idx;
                const double c = std::cos(angle);
                const double sn = std::sin(angle);
                shift[h * DH + i] = (bf16)(f32)(a[i] * c - b[i] * sn - a[i]);
                shift[h * DH + i + DH / 2] = (bf16)(f32)(a[i] * sn + b[i] * c - b[i]);
            }
        }
    }

    /// @brief Loads the output projection and the final norm.
    void load_head_weights(Q4NX& q4nx, buffer<u8>& lm_head_weights, buffer<bf16>& final_rms_weight) {
        {
            LOG_VERBOSE(1, "Loading final rms weights");
            q4nx.load_weights(final_rms_weight, final_norm.name);
            final_rms_weight.sync_to_device();
            final_norm.load();
        }
        {
            LOG_VERBOSE(1, "Loading lm_head weights");
            buffer<u8> w_lm_head;
            q4nx.load_weights(w_lm_head, lm_head.name);
            // the package pads the head to 32 rows, the kernel reads vocab_size_padded rows: the rest must be zero
            lm_head_weights.memset((u8)0);
            reorder_cpy(lm_head_weights.data(), w_lm_head, lm_head.shape[0], lm_head.dtype);
            lm_head_weights.sync_to_device();
            lm_head.load();
        }
    }
};

#endif
