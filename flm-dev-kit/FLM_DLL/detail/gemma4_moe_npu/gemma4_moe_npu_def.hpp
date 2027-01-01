// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file gemma4_moe_npu_def.hpp
/// \brief Gemma 4 MoE (26B-A4B) text backbone: config, buffer layout and weight loading.
/// \note Owns everything that describes the model on disk and in device memory. The
///       buffer layout is the one layer.xclbin reads (FLM_Xclbin/Gemma4_26B_A4B/
///       moe_decoding, see host/decoding_layer.hpp there):
///
///       proj buffer (Q4_K 32 x 256 blocks, 4736 B, in proj read order)
///         [q | k | v]   sliding, or [q | k] global (attention_k_eq_v: V is k_proj's output)
///         [o]           rows padded D -> D_PAD
///         [up | gate]   dense, 256 + 256 rows per round, each padded to dense_size
///         [down]        dense, rows padded D -> D_PAD
///         [experts]     expert e at e * expert_bytes: [channel 0 | channel 1]
///       rms buffer (bf16): the 7 norms in kernel order, then the folded router weight,
///         experts 0..63 (router) and 64..127 (router helper)
///       rope/rms buffer (bf16): [cos DH/2 | sin DH/2 | q_norm DH | k_norm DH]
///       kv cache (bf16): [K rows][V rows], a row = all KV heads; a sliding layer keeps a
///         ring of `sliding_window` rows, a global layer MAX_L rows
#pragma once
#include <cmath>
#include <cstring>
#include <iomanip>
#include <stdexcept>
#include <string>
#include <vector>
#include "lm_config.hpp"
#include "tensor_utils/q4_npu_eXpress.hpp"
#include "gemma4_moe_kvbfp.hpp"
#include "models/gemma4_moe/gemma4_moe_npu.hpp"

namespace gemma4_moe_detail {

constexpr size_t Q4K_BLOCK = 4736;      //!< one 32 x 256 Q4_K block in model.q4nx
constexpr int RB = 32;                  //!< rows of a Q4_K block
constexpr int CB = 256;                 //!< columns of a block
constexpr size_t Q8_HEAD_BLOCK = 4352;  //!< one 16 x 256 q8 block of lm_head.weight

/// \brief bytes of `rows` rows of a Q4_K matrix with `in_dim` columns
inline size_t q4k_bytes(size_t rows, size_t in_dim) {
    return rows / RB * (in_dim / CB) * Q4K_BLOCK;
}

/// \brief Q4_K blocks from the q4nx order into the order of the int8-mmul proj kernel
///        (_Q4K_x_int8 in moe_decoding/kernels/q4_core.h), in place:
///          qs     [256 columns][16 B] -> [k step 16][half t 2][16 columns][8 B]
///          scales [group 8][32 rows]  -> [h 2][t 2][a 4][16 rows], group = 4h + a
///          mins, S, M unchanged.
inline void q4k_relayout_for_mmul(u8* data, size_t bytes) {
    constexpr size_t SCALES = 0, QS = 512;
    const long long blocks = (long long)(bytes / Q4K_BLOCK);
    #pragma omp parallel for
    for (long long b = 0; b < blocks; b++) {
        u8 old[Q4K_BLOCK];
        u8* blk = data + (size_t)b * Q4K_BLOCK;
        memcpy(old, blk, Q4K_BLOCK);
        for (int k = 0; k < 16; k++)
            for (int t = 0; t < 2; t++)
                for (int c = 0; c < 16; c++)
                    memcpy(blk + QS + (k * 2 + t) * 128 + c * 8, old + QS + (k * 16 + c) * 16 + t * 8, 8);
        for (int h = 0; h < 2; h++)
            for (int t = 0; t < 2; t++)
                for (int a = 0; a < 4; a++)
                    memcpy(blk + SCALES + ((h * 2 + t) * 4 + a) * 16, old + SCALES + (4 * h + a) * 32 + 16 * t, 16);
    }
}

/// \brief A Q4_K matrix in the order the proj engine reads it: row blocks are taken
///        `vertical_blocks` at a time and interleaved block by block, so one shim BD
///        streams the blocks of `vertical_blocks` proj cores together.
inline void reorder_cpy(u8* dst, const u8* src, size_t src_bytes, int col, int vertical_blocks = 2) {
    const size_t blocks_per_row = col / CB;
    const size_t row_bytes = Q4K_BLOCK * blocks_per_row;
    if (src_bytes % row_bytes != 0 || (src_bytes / row_bytes) % vertical_blocks != 0) {
        throw std::runtime_error("gemma4_moe: reorder_cpy got a matrix that is not whole row groups");
    }
    const size_t rows = src_bytes / row_bytes;
    u8* dst_ptr = dst;
    for (size_t r = 0; r < rows; r += vertical_blocks) {
        for (size_t c = 0; c < blocks_per_row; c++) {
            for (int i = 0; i < vertical_blocks; i++) {
                memcpy(dst_ptr, src + (r + i) * row_bytes + c * Q4K_BLOCK, Q4K_BLOCK);
                dst_ptr += Q4K_BLOCK;
            }
        }
    }
}

/// \brief lm_head.weight (16 x 256 q8 blocks) in the order lm_head.xclbin reads it: a
///        column round is two contiguous halves, rows r+0/r+1 of a 4-row group for the
///        stream that feeds cores 0 and 1, rows r+2/r+3 for cores 2 and 3.
inline void reorder_cpy_lm_head(u8* dst, const u8* src, size_t src_bytes, int col, int vertical_blocks = 4) {
    const size_t blocks_per_row = col / CB;
    const size_t rows = src_bytes / Q8_HEAD_BLOCK / blocks_per_row;
    const int rows_per_stream = vertical_blocks / 2;
    u8* dst_ptr = dst;
    for (size_t r = 0; r < rows; r += vertical_blocks) {
        for (int half = 0; half < 2; half++) {
            for (size_t c = 0; c < blocks_per_row; c++) {
                for (int i = 0; i < rows_per_stream; i++) {
                    const size_t row = r + half * rows_per_stream + i;
                    if (row < rows) {
                        memcpy(dst_ptr, src + (row * blocks_per_row + c) * Q8_HEAD_BLOCK, Q8_HEAD_BLOCK);
                    }
                    else {
                        memset(dst_ptr, 0, Q8_HEAD_BLOCK);
                    }
                    dst_ptr += Q8_HEAD_BLOCK;
                }
            }
        }
    }
}

/// \brief [a rows 0..n | b rows 0..n | a rows n..2n | b rows n..2n | ...], n = rows_per_piece
inline std::vector<u8> interleave_rows(const u8* a, const u8* b, size_t rows, size_t rows_per_piece, size_t in_dim) {
    const size_t piece = q4k_bytes(rows_per_piece, in_dim);
    std::vector<u8> out(2 * q4k_bytes(rows, in_dim));
    u8* dst = out.data();
    for (size_t r = 0; r < rows; r += rows_per_piece) {
        memcpy(dst, a, piece);  dst += piece; a += piece;
        memcpy(dst, b, piece);  dst += piece; b += piece;
    }
    return out;
}

/// \brief a Q4_K tensor's bytes, padded with zero blocks to `rows` rows
inline std::vector<u8> load_q4k_padded(Q4NX& q4nx, const std::string& name, size_t rows, size_t in_dim) {
    buffer<u8> w;
    q4nx.load_weights(w, name);
    const size_t bytes = q4k_bytes(rows, in_dim);
    if (w.size() > bytes || w.size() % q4k_bytes(RB, in_dim) != 0) {
        throw std::runtime_error(name + ": " + std::to_string(w.size()) + " B does not fit "
                                 + std::to_string(rows) + " x " + std::to_string(in_dim));
    }
    std::vector<u8> out(bytes, 0);
    memcpy(out.data(), w.data(), w.size());
    return out;
}

} // namespace gemma4_moe_detail

/// \brief Gemma 4 MoE text backbone description (config.json + model.q4nx).
struct gemma4_moe_desc {
    static constexpr int NUM_NORMS = 7;
    static constexpr int PROJ_ROWS_PER_ROUND = 32 * 16;    //!< one proj round: 16 cores x 32 rows
    static constexpr int UP_GATE_ROWS_PER_ROUND = 256;     //!< dense up/gate interleave
    static constexpr int EXPERT_ROWS_PER_ROUND = 64;       //!< expert up/gate interleave

    // ---- dimensions (config.json) ----
    uint32_t num_hidden_layers = 0;
    uint32_t D = 0;                       //!< hidden_size
    uint32_t D_PAD = 0;                   //!< D rounded up to a whole proj round
    uint32_t intermediate_size = 0;       //!< dense MLP, as in the checkpoint
    uint32_t dense_size = 0;              //!< dense MLP, padded to whole 256-row pieces
    uint32_t moe_intermediate_size = 0;   //!< expert MLP, as in the checkpoint
    uint32_t expert_size = 0;             //!< expert MLP, padded to whole 256-row pieces
    uint32_t num_experts = 0;
    uint32_t top_k_experts = 0;
    uint32_t num_attention_heads = 0;
    uint32_t num_kv_heads = 0;            //!< global layers (num_global_key_value_heads)
    uint32_t swa_num_kv_heads = 0;        //!< sliding layers (num_key_value_heads)
    uint32_t DH = 0, DQ = 0, DK = 0;      //!< global head dim, q row, K row
    uint32_t SWA_DH = 0, SWA_DQ = 0, SWA_DK = 0;
    uint32_t sliding_window = 0;
    uint32_t vocab_size = 0;
    uint32_t vocab_size_padded = 0;
    f32 rms_norm_eps = 0.0f;
    f32 final_logit_softcapping = 0.0f;
    std::vector<gemma4_moe_layer_type_t> layer_types;

    // ---- RoPE ----
    f32 rope_theta_global = 0.0f;
    f32 rope_theta_swa = 0.0f;
    f32 partial_rotary_factor_global = 1.0f;
    f32 partial_rotary_factor_swa = 1.0f;
    /// inv_freq[j] for j < _DH/2, zero past the rotated part ("proportional" rope: the
    /// frequencies are laid out over the full head dim and truncated to RoPE_DIM/2).
    std::vector<f32> inv_freq_global;
    std::vector<f32> inv_freq_swa;

    // ---- proj buffer byte offsets, per layer kind ----
    struct proj_layout_t {
        size_t qkv = 0, o = 0, up = 0, down = 0, experts = 0, total = 0;
    };
    proj_layout_t proj_layout[gemma4_moe_total_layer_types];
    size_t expert_bytes = 0;
    size_t router_w_offset[2] = {0, 0};   //!< bf16 offsets of the router halves in the rms buffer
    size_t rms_elems = 0;

    gemma4_moe_desc() {}

    inline gemma4_moe_layer_type_t layer_type(int layer_idx) const { return layer_types[layer_idx]; }
    inline bool is_global_layer_idx(int layer_idx) const { return gemma4_moe_is_global_layer(layer_types[layer_idx]); }

    inline uint32_t head_dim(gemma4_moe_layer_type_t t) const { return gemma4_moe_is_global_layer(t) ? DH : SWA_DH; }
    inline uint32_t q_dim(gemma4_moe_layer_type_t t) const { return gemma4_moe_is_global_layer(t) ? DQ : SWA_DQ; }
    inline uint32_t k_dim(gemma4_moe_layer_type_t t) const { return gemma4_moe_is_global_layer(t) ? DK : SWA_DK; }
    /// \brief v_proj rows in the proj buffer: none on a global layer (attention_k_eq_v)
    inline uint32_t v_proj_dim(gemma4_moe_layer_type_t t) const { return gemma4_moe_is_global_layer(t) ? 0 : SWA_DK; }
    inline const std::vector<f32>& inv_freq(gemma4_moe_layer_type_t t) const {
        return gemma4_moe_is_global_layer(t) ? inv_freq_global : inv_freq_swa;
    }

    // ---- buffer sizes ----
    inline size_t get_proj_weights_byte_size(gemma4_moe_layer_type_t t) const { return proj_layout[t].total; }
    inline size_t get_rms_elems() const { return rms_elems; }
    inline size_t get_rope_rms_elems(gemma4_moe_layer_type_t t) const { return 3 * (size_t)head_dim(t); }
    /// \brief kv rows of one layer: a sliding layer only ever keeps `sliding_window` positions
    inline size_t get_kv_rows(gemma4_moe_layer_type_t t, uint32_t MAX_L) const {
        return gemma4_moe_is_global_layer(t) ? (size_t)MAX_L : (size_t)std::min(MAX_L, sliding_window);
    }
    /// \brief kv cache size of one layer, in bf16 elements: kvbfp head-major 8-token blocks
    ///        for global layers, [K rows][V rows] bf16 ring for sliding layers.
    inline size_t get_kv_cache_size(gemma4_moe_layer_type_t t, uint32_t MAX_L) const {
        if (gemma4_moe_is_global_layer(t)) {
            return gemma4_moe_kvbfp::cache_bf16_elems(MAX_L, num_kv_heads);
        }
        return get_kv_rows(t, MAX_L) * 2 * k_dim(t);
    }
    inline size_t get_lm_head_w_size() const {
        return (size_t)vocab_size_padded * D * 17 / 16;
    }

    /// \brief Parse config.json and lay out every buffer.
    inline void build(LM_Config& config) {
        using namespace gemma4_moe_detail;
        const nlohmann::json& jc = config._json_config;

        JSON_GET(num_hidden_layers,   jc, "num_hidden_layers",          0, uint32_t);
        JSON_GET(D,                   jc, "hidden_size",                0, uint32_t);
        JSON_GET(intermediate_size,   jc, "intermediate_size",          0, uint32_t);
        JSON_GET(moe_intermediate_size, jc, "moe_intermediate_size",    0, uint32_t);
        JSON_GET(num_experts,         jc, "num_experts",                0, uint32_t);
        JSON_GET(top_k_experts,       jc, "top_k_experts",              0, uint32_t);
        JSON_GET(num_attention_heads, jc, "num_attention_heads",        0, uint32_t);
        JSON_GET(swa_num_kv_heads,    jc, "num_key_value_heads",        0, uint32_t);
        JSON_GET(num_kv_heads,        jc, "num_global_key_value_heads", 0, uint32_t);
        JSON_GET(SWA_DH,              jc, "head_dim",                   0, uint32_t);
        JSON_GET(DH,                  jc, "global_head_dim",            0, uint32_t);
        JSON_GET(sliding_window,      jc, "sliding_window",             0, uint32_t);
        JSON_GET(vocab_size,          jc, "vocab_size",                 0, uint32_t);
        JSON_GET(rms_norm_eps,        jc, "rms_norm_eps",               0.0f, f32);
        JSON_GET(final_logit_softcapping, jc, "final_logit_softcapping", 0.0f, f32);
        bool k_eq_v = false;
        JSON_GET(k_eq_v,              jc, "attention_k_eq_v",           false, bool);

        const nlohmann::json& rope_params = cfg_sub(jc, "rope_parameters");
        const nlohmann::json& rope_full   = cfg_sub(rope_params, "full_attention");
        const nlohmann::json& rope_swa    = cfg_sub(rope_params, "sliding_attention");
        JSON_GET(rope_theta_global, rope_full, "rope_theta", 1000000.0f, f32);
        JSON_GET(rope_theta_swa,    rope_swa,  "rope_theta", 10000.0f, f32);
        JSON_GET(partial_rotary_factor_global, rope_full, "partial_rotary_factor", 1.0f, f32);
        JSON_GET(partial_rotary_factor_swa,    rope_swa,  "partial_rotary_factor", 1.0f, f32);

        // layer.xclbin is built for exactly this shape; anything else would run, wrongly
        if (num_hidden_layers == 0 || D % CB != 0 || num_experts != 128 || top_k_experts != 8 || !k_eq_v
            || DH == 0 || SWA_DH == 0 || sliding_window % 16 != 0 || num_hidden_layers > 30) {
            throw std::runtime_error("gemma4_moe: config.json does not describe the shape layer.xclbin was built for");
        }

        layer_types.resize(num_hidden_layers);
        const nlohmann::json& lt = cfg_sub(jc, "layer_types");
        for (uint32_t i = 0; i < num_hidden_layers; i++) {
            bool global = (i % 6) == 5;
            if (lt.is_array() && lt.size() == num_hidden_layers) {
                global = lt[i].get<std::string>() == "full_attention";
            }
            layer_types[i] = global ? gemma4_moe_global_layer : gemma4_moe_swa_layer;
        }

        D_PAD = (D + PROJ_ROWS_PER_ROUND - 1) / PROJ_ROWS_PER_ROUND * PROJ_ROWS_PER_ROUND;
        dense_size = (intermediate_size + CB - 1) / CB * CB;
        expert_size = (moe_intermediate_size + CB - 1) / CB * CB;
        DQ = DH * num_attention_heads;
        DK = DH * num_kv_heads;
        SWA_DQ = SWA_DH * num_attention_heads;
        SWA_DK = SWA_DH * swa_num_kv_heads;
        vocab_size_padded = (vocab_size + 1024 - 1) / 1024 * 1024;

        _build_inv_freq(inv_freq_global, DH, (uint32_t)(DH * partial_rotary_factor_global), rope_theta_global);
        _build_inv_freq(inv_freq_swa, SWA_DH, (uint32_t)(SWA_DH * partial_rotary_factor_swa), rope_theta_swa);

        expert_bytes = 2 * q4k_bytes(expert_size, D) + q4k_bytes(D, expert_size);
        for (int t = 0; t < gemma4_moe_total_layer_types; t++) {
            const gemma4_moe_layer_type_t type = (gemma4_moe_layer_type_t)t;
            proj_layout_t& p = proj_layout[t];
            p.qkv = 0;
            p.o = p.qkv + q4k_bytes(q_dim(type) + k_dim(type) + v_proj_dim(type), D);
            p.up = p.o + q4k_bytes(D_PAD, q_dim(type));
            p.down = p.up + q4k_bytes(2 * dense_size, D);
            p.experts = p.down + q4k_bytes(D_PAD, dense_size);
            p.total = p.experts + (size_t)num_experts * expert_bytes;
            if (p.total >= 512ull * 1024 * 1024) {
                throw std::runtime_error("gemma4_moe: a layer's proj buffer does not fit one 512 MB BO");
            }
        }
        router_w_offset[0] = (size_t)NUM_NORMS * D;
        router_w_offset[1] = router_w_offset[0] + (size_t)(num_experts / 2) * D;
        rms_elems = router_w_offset[1] + (size_t)(num_experts / 2) * D;

        DEBUG_BLOCK(1,
        std::cout << "============== gemma4_moe_desc ==============" << std::endl;
        std::cout << std::left << std::setw(28) << "num_hidden_layers"     << " = " << num_hidden_layers << std::endl;
        std::cout << std::left << std::setw(28) << "D / D_PAD"             << " = " << D << " / " << D_PAD << std::endl;
        std::cout << std::left << std::setw(28) << "dense / expert size"   << " = " << dense_size << " / " << expert_size << std::endl;
        std::cout << std::left << std::setw(28) << "experts / top k"       << " = " << num_experts << " / " << top_k_experts << std::endl;
        std::cout << std::left << std::setw(28) << "DH / DQ / DK"          << " = " << DH << " / " << DQ << " / " << DK << std::endl;
        std::cout << std::left << std::setw(28) << "SWA DH / DQ / DK"      << " = " << SWA_DH << " / " << SWA_DQ << " / " << SWA_DK << std::endl;
        std::cout << std::left << std::setw(28) << "sliding_window"        << " = " << sliding_window << std::endl;
        std::cout << std::left << std::setw(28) << "proj MiB (swa/global)" << " = " << proj_layout[0].total / (1 << 20) << " / " << proj_layout[1].total / (1 << 20) << std::endl;
        std::cout << std::left << std::setw(28) << "vocab_size"            << " = " << vocab_size << " (" << vocab_size_padded << " padded)" << std::endl;
        std::cout << "=============================================" << std::endl;
        )
    }

    /// \brief Load one layer into its device buffers (host side only, no sync).
    /// \param layer_scalar  out: layer_output_scale, for the rms core's RTP
    /// \param expert_scale  out: the per-expert output scales, for the router's RTPs
    inline void load_layer_weights(int layer_idx, Q4NX& q4nx, buffer<u8>& proj, buffer<bf16>& rms,
                                   buffer<bf16>& rope_rms, bf16& layer_scalar, std::vector<float>& expert_scale) {
        using namespace gemma4_moe_detail;
        const gemma4_moe_layer_type_t type = layer_types[layer_idx];
        const proj_layout_t& pl = proj_layout[type];
        const std::string p = "model.layer." + std::to_string(layer_idx) + ".";
        const uint32_t _DQ = q_dim(type), _DK = k_dim(type), _DH = head_dim(type);
        u8* w_ptr_begin = proj.data();
        memset(w_ptr_begin, 0, proj.size());

        // q, k (, v): one matrix, RoPE takes [q | k | v] in this order
        {
            u8* w_ptr = w_ptr_begin + pl.qkv;
            auto w_q = load_q4k_padded(q4nx, p + "self_attn.q_proj.weight", _DQ, D);
            auto w_k = load_q4k_padded(q4nx, p + "self_attn.k_proj.weight", _DK, D);
            reorder_cpy(w_ptr, w_q.data(), w_q.size(), D);
            w_ptr += w_q.size();
            reorder_cpy(w_ptr, w_k.data(), w_k.size(), D);
            w_ptr += w_k.size();
            if (v_proj_dim(type) > 0) {
                auto w_v = load_q4k_padded(q4nx, p + "self_attn.v_proj.weight", v_proj_dim(type), D);
                reorder_cpy(w_ptr, w_v.data(), w_v.size(), D);
                w_ptr += w_v.size();
            }
            if (w_ptr != w_ptr_begin + pl.o) throw std::runtime_error(p + "qkv does not end at the o offset");
        }
        // o_proj, rows padded D -> D_PAD
        {
            auto w_o = load_q4k_padded(q4nx, p + "self_attn.o_proj.weight", D_PAD, _DQ);
            reorder_cpy(w_ptr_begin + pl.o, w_o.data(), w_o.size(), _DQ);
        }
        // dense MLP up/gate: one proj round (16 cores x 32 rows) is [up 256 | gate 256]
        {
            auto w_up = load_q4k_padded(q4nx, p + "mlp.up_proj.weight", dense_size, D);
            auto w_gate = load_q4k_padded(q4nx, p + "mlp.gate_proj.weight", dense_size, D);
            auto both = interleave_rows(w_up.data(), w_gate.data(), dense_size, UP_GATE_ROWS_PER_ROUND, D);
            reorder_cpy(w_ptr_begin + pl.up, both.data(), both.size(), D);
            // down: K is already padded to dense_size in model.q4nx; rows D -> D_PAD
            auto w_down = load_q4k_padded(q4nx, p + "mlp.down_proj.weight", D_PAD, dense_size);
            reorder_cpy(w_ptr_begin + pl.down, w_down.data(), w_down.size(), dense_size);
        }
        _load_moe_weights(p, q4nx, w_ptr_begin + pl.experts);

        // every proj weight block into the int8-mmul kernel's order
        q4k_relayout_for_mmul(w_ptr_begin, proj.size());

        // the 7 norms, in the order rms_residual uses them
        std::vector<buffer<bf16>> norms(NUM_NORMS);
        {
            static const char* norm_names[NUM_NORMS] = {
                "input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm_2",
                "pre_feedforward_layernorm", "post_feedforward_layernorm_1", "post_feedforward_layernorm_2",
                "post_feedforward_layernorm"};
            for (int i = 0; i < NUM_NORMS; i++) {
                q4nx.load_weights(norms[i], p + norm_names[i] + ".weight");
                if (norms[i].size() != (size_t)D) throw std::runtime_error(p + norm_names[i] + " is not D long");
                memcpy(rms.data() + (size_t)i * D, norms[i].data(), D * sizeof(bf16));
            }
        }
        // Router weight. The reference router is softmax(W (rms(h1) * scale * D^-0.5));
        // the router core gets pre_feedforward_layernorm_2(h1) = rms(h1) * w (the MoE
        // input), so W' = W * scale * D^-0.5 / w. Stored in the order the router reads
        // it: 32-expert x 256-input blocks, expert-block major, each block input-major
        // with the 32 experts adjacent; experts 0..63 then 64..127 (router helper).
        {
            buffer<float> w_router, scale;
            q4nx.load_weights(w_router, p + "moe_router.weight");
            q4nx.load_weights(scale, p + "moe_router.scale");
            if (w_router.size() != (size_t)num_experts * D || scale.size() != (size_t)D) {
                throw std::runtime_error(p + "moe_router has an unexpected shape");
            }
            const buffer<bf16>& w_moe_in = norms[2];
            std::vector<double> fold(D);
            for (uint32_t d = 0; d < D; d++) {
                const double w = (float)w_moe_in[d];
                fold[d] = std::fabs(w) < 1e-12 ? 0.0 : (double)scale[d] / std::sqrt((double)D) / w;
            }
            constexpr int ROW_BLOCK = 32;   // experts per block
            constexpr int COL_BLOCK = 256;  // inputs per block
            const int half = num_experts / 2;
            for (int h = 0; h < 2; h++) {
                bf16* dst = rms.data() + router_w_offset[h];
                for (int eb = h * half; eb < (h + 1) * half; eb += ROW_BLOCK) {
                    for (uint32_t db = 0; db < D; db += COL_BLOCK) {
                        for (uint32_t d = db; d < db + COL_BLOCK; d++) {
                            for (int e = eb; e < eb + ROW_BLOCK; e++) {
                                *dst++ = bf16((float)(w_router[(size_t)e * D + d] * fold[d]));
                            }
                        }
                    }
                }
            }
        }
        // per-expert scale and the layer scalar, both RTP writes
        {
            buffer<float> es;
            q4nx.load_weights(es, p + "moe_expert_scale");
            if (es.size() != (size_t)num_experts) throw std::runtime_error(p + "moe_expert_scale is not num_experts long");
            expert_scale.assign(es.data(), es.data() + num_experts);
            buffer<float> scalar;
            q4nx.load_weights(scalar, p + "layer_output_scale.weight");
            layer_scalar = bf16(scalar[0]);
        }
        // q_norm / k_norm after the RoPE table
        {
            buffer<bf16> q_norm, k_norm;
            q4nx.load_weights(q_norm, p + "self_attn.q_norm.weight");
            q4nx.load_weights(k_norm, p + "self_attn.k_norm.weight");
            if (q_norm.size() != (size_t)_DH || k_norm.size() != (size_t)_DH) {
                throw std::runtime_error(p + "q_norm / k_norm are not head_dim long");
            }
            memcpy(rope_rms.data() + _DH, q_norm.data(), _DH * sizeof(bf16));
            memcpy(rope_rms.data() + 2 * _DH, k_norm.data(), _DH * sizeof(bf16));
        }
    }

    /// \brief model.norm.weight (D bf16) to `dst`; lm_head.xclbin reads it right after the hidden state
    inline void load_final_norm(Q4NX& q4nx, bf16* dst) const {
        buffer<bf16> w;
        q4nx.load_weights(w, "model.norm.weight");
        if (w.size() != (size_t)D) throw std::runtime_error("gemma4_moe: model.norm.weight is not D long");
        memcpy(dst, w.data(), D * sizeof(bf16));
    }

    /// \brief lm_head.weight into the lm_head buffer, in lm_head.xclbin's read order
    inline void load_lm_head_weights(Q4NX& q4nx, buffer<u8>& dst) const {
        buffer<u8> tmp;
        q4nx.load_weights(tmp, "lm_head.weight");
        if (tmp.size() != (size_t)vocab_size * D * 17 / 16) {
            throw std::runtime_error("gemma4_moe: lm_head.weight is not vocab x D in 16 x 256 q8 blocks");
        }
        dst.memset(0);
        gemma4_moe_detail::reorder_cpy_lm_head(dst.data(), tmp.data(), tmp.size(), D, 4);
    }

private:
    static inline void _build_inv_freq(std::vector<f32>& inv_freq, uint32_t head_dim, uint32_t rope_dim, f32 theta) {
        inv_freq.assign(head_dim / 2, 0.0f);
        for (uint32_t i = 0; i < rope_dim / 2; i++) {
            inv_freq[i] = (f32)(1.0 / std::pow((double)theta, (2.0 * i) / head_dim));
        }
    }

    /// \brief Routed expert weights, in the order the proj engine reads them. One expert
    ///        is [channel 0 stream | channel 1 stream] at e * expert_bytes (the router uses
    ///        the same offsets); each channel stream is that channel's up/gate blocks then
    ///        its down blocks, so the router starts one linear BD per channel per expert.
    ///          up/gate rows (padded to expert_size): the 4 cores of a column take 4 row
    ///            blocks per round; with 64-row pieces cores 0, 1 make up and cores 2, 3
    ///            make gate, so one round of a column is [up 64 | gate 64]
    ///          down rows: in order (K already expert_size in model.q4nx)
    ///          channels: reorder_cpy(..., 4) puts the 4 blocks of a group next to each
    ///            other; channel 0 feeds cores 0, 1 (the first 2), channel 1 cores 2, 3
    inline void _load_moe_weights(const std::string& p, Q4NX& q4nx, u8* experts_begin) {
        using namespace gemma4_moe_detail;
        buffer<u8> w_up_exps, w_gate_exps, w_down_exps;
        q4nx.load_weights(w_up_exps, p + "mlp.up_exps_proj.weight");
        q4nx.load_weights(w_gate_exps, p + "mlp.gate_exps_proj.weight");
        q4nx.load_weights(w_down_exps, p + "mlp.down_exps_proj.weight");
        const size_t up_src = w_up_exps.size() / num_experts;
        const size_t down_src = w_down_exps.size() / num_experts;
        if (w_gate_exps.size() != w_up_exps.size() || up_src % q4k_bytes(RB, D) != 0
            || down_src != q4k_bytes(D, expert_size)) {
            throw std::runtime_error(p + "expert weights have an unexpected shape");
        }
        const size_t up_bytes = q4k_bytes(expert_size, D);
        const size_t channel_bytes = expert_bytes / 2;
        const size_t group = 4 * Q4K_BLOCK;

        #pragma omp parallel for
        for (int e = 0; e < (int)num_experts; e++) {
            std::vector<u8> up(up_bytes, 0), gate(up_bytes, 0);
            std::vector<u8> gate_up(2 * up_bytes), down(down_src);
            memcpy(up.data(), w_up_exps.data() + e * up_src, up_src);       // padding rows stay 0
            memcpy(gate.data(), w_gate_exps.data() + e * up_src, up_src);
            auto both = interleave_rows(up.data(), gate.data(), expert_size, EXPERT_ROWS_PER_ROUND, D);
            reorder_cpy(gate_up.data(), both.data(), both.size(), D, 4);
            reorder_cpy(down.data(), w_down_exps.data() + e * down_src, down_src, expert_size, 4);

            // ch0 takes the first 2 blocks of every group of 4, ch1 the last 2
            u8* ch0 = experts_begin + (size_t)e * expert_bytes;
            u8* ch1 = ch0 + channel_bytes;
            for (const std::vector<u8>* src : {&gate_up, &down}) {
                for (size_t g = 0; g < src->size(); g += group) {
                    memcpy(ch0, src->data() + g, group / 2);              ch0 += group / 2;
                    memcpy(ch1, src->data() + g + group / 2, group / 2);  ch1 += group / 2;
                }
            }
        }
    }
};
