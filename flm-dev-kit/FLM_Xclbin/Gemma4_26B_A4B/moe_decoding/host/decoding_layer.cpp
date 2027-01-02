// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#include "decoding_layer.hpp"

#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>

namespace {
constexpr size_t Q4K_BLOCK = 4736;      // one 32 x 256 Q4_K block in model.q4nx
constexpr int RB = QXNX_ROW_BLOCK_SIZE; // 32 rows
constexpr int CB = QXNX_COL_BLOCK_SIZE; // 256 columns

// bytes of `rows` rows of a Q4_K matrix with `in_dim` columns
inline size_t q4k_bytes(size_t rows, size_t in_dim) {
    return rows / RB * (in_dim / CB) * Q4K_BLOCK;
}
}

decoding_layer::decoding_layer(model_list::model_t model_type, LM_Config& lm_config, npu_app_manager* layer_app_mgr, int layer_idx, int context_length)
    : model_type(model_type), lm_config(lm_config), layer_app_mgr(layer_app_mgr), layer_idx(layer_idx), MAX_L(context_length) {
    LOG_VERBOSE(1, "Initializing decoding layer " << layer_idx);

    this->layer_app = this->layer_app_mgr->create_app();
    this->current_context_length = 0;

    is_swa = model_list::is_sliding_layer(model_type, layer_idx);
    D = lm_config.hidden_size;
    D_PAD = model_list::get_model_dim_pad(model_type);
    DH = is_swa ? lm_config.head_dim : lm_config.global_head_dim;
    num_kv_heads = is_swa ? lm_config.num_key_value_heads : lm_config.num_global_key_value_heads;
    DQ = lm_config.num_attention_heads * DH;
    DK = num_kv_heads * DH;
    DV = is_swa ? DK : 0;      // global: k_eq_v, V comes out of k_proj
    dense_size = model_list::get_dense_size(model_type);
    intermediate_size = model_list::get_moe_intermediate_size(model_type);
    JSON_GET(this->num_experts, lm_config._json_config, "num_experts", 0, int);
    window = model_list::get_sliding_window(model_type);
    assert(D > 0 && DH > 0 && num_kv_heads > 0 && num_experts == 128);
    assert(D_PAD % CB == 0 && D % CB == 0);

    // RoPE frequencies in double, as transformers ("default" for sliding,
    // "proportional" for global: theta^(-2i / DH) for the first RoPE_DIM / 2)
    RoPE_DIM = is_swa ? DH : int(DH * model_list::get_global_rope_partial_factor(model_type));
    const double theta = model_list::get_rope_theta(model_type, is_swa);
    rope_freqs.resize(RoPE_DIM / 2);
    for (int i = 0; i < RoPE_DIM / 2; i++) {
        rope_freqs[i] = (float)(1.0 / std::pow(theta, (2.0 * i) / DH));
    }

    // _move_kv_cache reads whole 16-row chunks
    assert(MAX_L % L_CHUNK == 0 && window % L_CHUNK == 0);
    kv_rows = is_swa ? std::min(MAX_L, window) : MAX_L;
    kv_cache_size = is_swa
        ? (size_t)kv_rows * 2 * DK                                              // [K rows][V rows]
        : gemma4_kvbfp::cache_bf16_elems((uint32_t)MAX_L, (uint32_t)num_kv_heads);

    // proj weight buffer (see decoding_layer.hpp)
    const int qkv_rows = DQ + DK + DV;
    expert_bytes = 2 * q4k_bytes(intermediate_size, D) + q4k_bytes(D, intermediate_size);
    w_qkv_offset = 0;
    w_o_offset = w_qkv_offset + q4k_bytes(qkv_rows, D);
    w_up_offset = w_o_offset + q4k_bytes(D_PAD, DQ);
    w_down_offset = w_up_offset + q4k_bytes(2 * dense_size, D);
    w_exp_offset = w_down_offset + q4k_bytes(D_PAD, dense_size);
    const size_t proj_bytes = w_exp_offset + (size_t)num_experts * expert_bytes;
    assert(proj_bytes < 512ull * 1024 * 1024);  // one BO, 512 MB at most

    // rms buffer: 7 norms, then the two router weight halves
    router_w_offset[0] = (size_t)NUM_NORMS * D;
    router_w_offset[1] = router_w_offset[0] + (size_t)(num_experts / 2) * D;
    const size_t rms_elems = router_w_offset[1] + (size_t)(num_experts / 2) * D;

    _read_rtp_addresses(lm_config.layer_xclbin_name);

    LOG_VERBOSE(1, "Decoding layer config: " << (is_swa ? "sliding" : "global") << ", D " << D << ", DQ " << DQ
                   << ", DK " << DK << ", DV " << DV << ", RoPE dim " << RoPE_DIM << ", KV rows " << kv_rows
                   << ", proj " << proj_bytes / (1024 * 1024) << " MiB");

    // [0, D): layer input, then layer output; [D, D_PAD) stays 0 (rms reads D_PAD)
    this->hidden_states_buffer = this->layer_app.create_bo_buffer<bf16>(D_PAD);
    this->hidden_states_buffer.memset((bf16)0.0f);
    this->all_proj_weight_buffer = this->layer_app.create_bo_buffer<u8>(proj_bytes);
    this->rms_weights_buffer = this->layer_app.create_bo_buffer<bf16>(rms_elems);
    this->rope_rms_buffer = this->layer_app.create_bo_buffer<bf16>(3 * DH);   // cos | sin | q_norm | k_norm
    this->kv_cache = this->layer_app.create_bo_buffer<bf16>(kv_cache_size);
    this->kv_cache.memset((bf16)0.0f);
    this->kv_cache.sync_to_device();
    this->expert_scale = buffer<float>(num_experts);
}

// The xclbin build writes the address of every RTP buffer to
// rtp_addresses.txt next to layer.xclbin, one "RTP_<name> <address>" per line.
void decoding_layer::_read_rtp_addresses(const std::string& xclbin_path){
    std::filesystem::path rtp_path = std::filesystem::path(xclbin_path).parent_path() / "rtp_addresses.txt";
    std::ifstream file(rtp_path);
    if (!file.is_open()) {
        header_print("error", "Cannot open " << rtp_path.string());
        exit(1);
    }
    std::map<std::string, uint32_t> addr;
    std::string name;
    uint32_t value;
    while (file >> name >> value) {
        addr[name] = value;
    }
    auto lookup = [&](const std::string& key) {
        if (addr.count(key) == 0) {
            header_print("error", key << " not in " << rtp_path.string());
            exit(1);
        }
        return addr[key];
    };
    auto rc = [](const int t[2]) { return std::to_string(t[0]) + "_" + std::to_string(t[1]); };
    for (int i = 0; i < 4; i++) {
        l_kvbfp_address[i] = lookup("RTP_L_attn_kvbfp_core_" + rc(attn_kvbfp_rc[i]));
    }
    for (int i = 0; i < 2; i++) {
        swa_l_qk_address[i] = lookup("RTP_L_swa_attn_qk_core_" + rc(swa_attn_qk_rc[i]));
        swa_l_kv_address[i] = lookup("RTP_L_swa_attn_kv_core_" + rc(swa_attn_kv_rc[i]));
    }
    proj_swa_address = lookup("RTP_PROJ_IS_SWA_BUFFER_2_0");
    rms_swa_address = lookup("RTP_RMS_IS_SWA_BUFFER_" + rc(rms_rc));
    router_scale_address = lookup("RTP_router_expert_scale");
    router_layer_address = lookup("RTP_router_layer");
}

/// Q4_K blocks (32 rows x 256 columns, 4736 B) from the q4nx order into the
/// order of the int8-mmul kernel (_Q4K_x_int8 in kernels/q4_core.h), in place:
///   qs     [256 columns][16 B]           -> [k step 16][half t 2][16 columns][8 B]
///          (byte b of a column holds rows 2b, 2b + 1; half t = rows 16t .. 16t+15)
///   scales [group 8][32 rows]            -> [h 2][t 2][a 4][16 rows], group = 4h + a
///   mins, S, M unchanged.
/// One B matrix of the mmul (16 columns x 16 rows) is then 128 contiguous bytes.
void decoding_layer::q4k_relayout_for_mmul(u8* data, size_t bytes)
{
    constexpr size_t BLOCK = 4736, SCALES = 0, QS = 512;
    assert(bytes % BLOCK == 0);
    std::vector<u8> old(BLOCK);
    for (size_t off = 0; off < bytes; off += BLOCK) {
        u8* blk = data + off;
        memcpy(old.data(), blk, BLOCK);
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

/// Lays a Q4_K matrix out in the order the proj engine reads it: row blocks are
/// taken vertical_blocks at a time and interleaved block by block, so one shim
/// BD streams the blocks of vertical_blocks proj cores together.
void decoding_layer::reorder_cpy(u8* dst, const u8* src, size_t src_bytes, int col, int vertical_blocks)
{
    const size_t blocks_per_row = col / CB;
    const size_t row_bytes = Q4K_BLOCK * blocks_per_row;
    assert(src_bytes % row_bytes == 0);
    const size_t rows = src_bytes / row_bytes;
    assert(rows % vertical_blocks == 0);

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

// a Q4_K tensor's bytes, padded with zero blocks to `rows` rows
static std::vector<u8> load_q4k_padded(Q4NX& q4nx, const std::string& name, size_t rows, size_t in_dim) {
    buffer<u8> w;
    q4nx.load_weights(w, name);
    const size_t bytes = q4k_bytes(rows, in_dim);
    if (w.size() > bytes || w.size() % q4k_bytes(RB, in_dim) != 0) {
        header_print("error", name << ": " << w.size() << " B does not fit " << rows << " x " << in_dim);
        exit(1);
    }
    std::vector<u8> out(bytes, 0);
    memcpy(out.data(), w.data(), w.size());
    return out;
}

// [a rows 0..n | b rows 0..n | a rows n..2n | b rows n..2n | ...], n = rows_per_piece
static std::vector<u8> interleave_rows(const u8* a, const u8* b, size_t rows, size_t rows_per_piece, size_t in_dim) {
    const size_t piece = q4k_bytes(rows_per_piece, in_dim);
    std::vector<u8> out(2 * q4k_bytes(rows, in_dim));
    u8* dst = out.data();
    for (size_t r = 0; r < rows; r += rows_per_piece) {
        memcpy(dst, a, piece);  dst += piece; a += piece;
        memcpy(dst, b, piece);  dst += piece; b += piece;
    }
    return out;
}

void decoding_layer::load_weights(Q4NX& q4nx) {
    const std::string p = "model.layer." + std::to_string(layer_idx) + ".";
    u8* w_ptr_begin = this->all_proj_weight_buffer.data();
    this->all_proj_weight_buffer.memset(0);

    // q, k (, v): one matrix, RoPE takes [q | k | v] in this order
    {
        LOG_VERBOSE(1, "Loading qkv weights");
        u8* w_ptr = w_ptr_begin + w_qkv_offset;
        auto w_q = load_q4k_padded(q4nx, p + "self_attn.q_proj.weight", DQ, D);
        auto w_k = load_q4k_padded(q4nx, p + "self_attn.k_proj.weight", DK, D);
        reorder_cpy(w_ptr, w_q.data(), w_q.size(), D);
        w_ptr += w_q.size();
        reorder_cpy(w_ptr, w_k.data(), w_k.size(), D);
        w_ptr += w_k.size();
        if (is_swa) {
            auto w_v = load_q4k_padded(q4nx, p + "self_attn.v_proj.weight", DV, D);
            reorder_cpy(w_ptr, w_v.data(), w_v.size(), D);
            w_ptr += w_v.size();
        }
        assert(w_ptr == w_ptr_begin + w_o_offset);
    }
    // o_proj, rows padded D -> D_PAD
    {
        LOG_VERBOSE(1, "Loading o weights");
        auto w_o = load_q4k_padded(q4nx, p + "self_attn.o_proj.weight", D_PAD, DQ);
        reorder_cpy(w_ptr_begin + w_o_offset, w_o.data(), w_o.size(), DQ);
    }
    // dense MLP up/gate: one proj round (16 cores x 32 rows) is [up 256 | gate 256]
    {
        LOG_VERBOSE(1, "Loading dense MLP weights");
        constexpr int ROWS_PER_ROUND = 256;   // UP_GATE_OUTDIM_REORDEER
        auto w_up = load_q4k_padded(q4nx, p + "mlp.up_proj.weight", dense_size, D);
        auto w_gate = load_q4k_padded(q4nx, p + "mlp.gate_proj.weight", dense_size, D);
        auto both = interleave_rows(w_up.data(), w_gate.data(), dense_size, ROWS_PER_ROUND, D);
        reorder_cpy(w_ptr_begin + w_up_offset, both.data(), both.size(), D);
        // down: K is already padded to dense_size in model.q4nx; rows D -> D_PAD
        auto w_down = load_q4k_padded(q4nx, p + "mlp.down_proj.weight", D_PAD, dense_size);
        reorder_cpy(w_ptr_begin + w_down_offset, w_down.data(), w_down.size(), dense_size);
    }
    _load_moe_weights(q4nx);

    // every proj weight block into the int8-mmul kernel's order (q4_core.h)
    if (Q4K_INT8_MMUL) {
        q4k_relayout_for_mmul(this->all_proj_weight_buffer.data(), this->all_proj_weight_buffer.size());
    }

    // the 7 norms, in the order rms_residual uses them
    std::vector<buffer<bf16>> norms(NUM_NORMS);
    {
        LOG_VERBOSE(1, "Loading norm weights");
        static const char* norm_names[NUM_NORMS] = {
            "input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm_2",
            "pre_feedforward_layernorm", "post_feedforward_layernorm_1", "post_feedforward_layernorm_2",
            "post_feedforward_layernorm"};
        for (int i = 0; i < NUM_NORMS; i++) {
            q4nx.load_weights(norms[i], p + norm_names[i] + ".weight");
            assert(norms[i].size() == (size_t)D);
            memcpy(this->rms_weights_buffer.data() + (size_t)i * D, norms[i].data(), D * sizeof(bf16));
        }
    }
    // Router weight. The reference router is softmax(W (rms(h1) * scale * D^-0.5));
    // the router gets pre_feedforward_layernorm_2(h1) = rms(h1) * w (the MoE input),
    // so W' = W * scale * D^-0.5 / w. Stored in the order the router reads it:
    // 32-expert x 256-input blocks, expert-block major, each block input-major
    // with the 32 experts adjacent; experts 0..63 then 64..127 (router helper).
    {
        LOG_VERBOSE(1, "Loading router weights");
        buffer<float> w_router, scale;
        q4nx.load_weights(w_router, p + "moe_router.weight");
        q4nx.load_weights(scale, p + "moe_router.scale");
        assert(w_router.size() == (size_t)num_experts * D && scale.size() == (size_t)D);
        const buffer<bf16>& w_moe_in = norms[2];
        std::vector<double> fold(D);
        double min_abs_w = 1e30;
        for (int d = 0; d < D; d++) {
            const double w = (float)w_moe_in[d];
            min_abs_w = std::min(min_abs_w, std::fabs(w));
            fold[d] = std::fabs(w) < 1e-12 ? 0.0 : (double)scale[d] / std::sqrt((double)D) / w;
        }
        if (min_abs_w < 1e-3) {
            header_print("warning", "layer " << layer_idx << ": pre_feedforward_layernorm_2 has |w| down to "
                         << min_abs_w << "; the router weight fold divides by it");
        }
        constexpr int ROW_BLOCK = 32;     // router_weight_row_block (experts per block)
        constexpr int COL_BLOCK = 256;    // router_weight_col_block (inputs per block)
        const int half = num_experts / 2;
        for (int h = 0; h < 2; h++) {
            bf16* dst = this->rms_weights_buffer.data() + router_w_offset[h];
            for (int eb = h * half; eb < (h + 1) * half; eb += ROW_BLOCK) {
                for (int db = 0; db < D; db += COL_BLOCK) {
                    for (int d = db; d < db + COL_BLOCK; d++) {
                        for (int e = eb; e < eb + ROW_BLOCK; e++) {
                            *dst++ = bf16((float)(w_router[(size_t)e * D + d] * fold[d]));
                        }
                    }
                }
            }
        }
    }
    // per-expert scale (RTP writes, see _gen_sequence) and the layer scalar
    {
        q4nx.load_weights(this->expert_scale, p + "moe_expert_scale");
        assert(this->expert_scale.size() == (size_t)num_experts);
        buffer<float> scalar;
        q4nx.load_weights(scalar, p + "layer_output_scale.weight");
        this->layer_scalar = bf16(scalar[0]);
    }
    // q_norm / k_norm after the RoPE table
    {
        buffer<bf16> q_norm, k_norm;
        q4nx.load_weights(q_norm, p + "self_attn.q_norm.weight");
        q4nx.load_weights(k_norm, p + "self_attn.k_norm.weight");
        assert(q_norm.size() == (size_t)DH && k_norm.size() == (size_t)DH);
        memcpy(this->rope_rms_buffer.data() + DH, q_norm.data(), DH * sizeof(bf16));
        memcpy(this->rope_rms_buffer.data() + 2 * DH, k_norm.data(), DH * sizeof(bf16));
    }

    this->_set_rope_weights(0);
    this->kv_cache.memset((bf16)0.0f);

    this->hidden_states_buffer.sync_to_device();
    this->all_proj_weight_buffer.sync_to_device();
    this->rms_weights_buffer.sync_to_device();
    this->rope_rms_buffer.sync_to_device();
    this->kv_cache.sync_to_device();
    LOG_VERBOSE(1, "Weights ready");
}

/// Routed expert weights, in the order the proj engine reads them (see
/// models/gemma4-26b-a4b.h). One expert = [channel 0 stream | channel 1 stream],
/// expert e at w_exp_offset + e * expert_bytes (the router uses the same
/// offsets). Each channel stream is that channel's up/gate blocks then its down
/// blocks, in the order the proj cores read them, so the router starts one
/// linear BD per channel per expert.
///   up/gate rows (704 padded to 768): the 4 cores of a column take 4 row blocks
///     per round; with 64-row pieces cores 0, 1 make up and cores 2, 3 make
///     gate, so one round of a column is [up 64 | gate 64]
///   down rows: in order (K already 768 in model.q4nx)
///   channels: reorder_cpy(..., 4) puts the 4 blocks of a group next to each
///     other; channel 0 feeds cores 0, 1 (the first 2), channel 1 cores 2, 3
void decoding_layer::_load_moe_weights(Q4NX& q4nx) {
    constexpr int EXPERT_ROWS_PER_ROUND = 64;    // EXP_UP_GATE_OUTDIM_REORDER
    const std::string p = "model.layer." + std::to_string(layer_idx) + ".";
    LOG_VERBOSE(1, "Loading routed expert weights");
    buffer<u8> w_up_exps, w_gate_exps, w_down_exps;
    q4nx.load_weights(w_up_exps, p + "mlp.up_exps_proj.weight");
    q4nx.load_weights(w_gate_exps, p + "mlp.gate_exps_proj.weight");
    q4nx.load_weights(w_down_exps, p + "mlp.down_exps_proj.weight");
    const size_t up_src = w_up_exps.size() / num_experts;          // 704 rows
    const size_t down_src = w_down_exps.size() / num_experts;
    assert(w_gate_exps.size() == w_up_exps.size() && up_src % q4k_bytes(RB, D) == 0);
    assert(down_src == q4k_bytes(D, intermediate_size));
    const size_t up_bytes = q4k_bytes(intermediate_size, D);       // 768 rows
    const size_t channel_bytes = expert_bytes / 2;
    const size_t group = 4 * Q4K_BLOCK;

    // ch0 takes the first 2 blocks of every group of `src`, ch1 the last 2
    auto split_channels = [&](u8*& ch0, u8*& ch1, const u8* src, size_t bytes) {
        assert(bytes % group == 0);
        for (size_t g = 0; g < bytes; g += group) {
            memcpy(ch0, src + g, group / 2);              ch0 += group / 2;
            memcpy(ch1, src + g + group / 2, group / 2);  ch1 += group / 2;
        }
    };

    std::vector<u8> up(up_bytes, 0), gate(up_bytes, 0);
    std::vector<u8> gate_up(2 * up_bytes), down(down_src);
    u8* w_ptr_begin = this->all_proj_weight_buffer.data();
    for (int e = 0; e < num_experts; e++) {
        memcpy(up.data(), w_up_exps.data() + e * up_src, up_src);       // rows 704..767 stay 0
        memcpy(gate.data(), w_gate_exps.data() + e * up_src, up_src);
        auto both = interleave_rows(up.data(), gate.data(), intermediate_size, EXPERT_ROWS_PER_ROUND, D);
        reorder_cpy(gate_up.data(), both.data(), both.size(), D, 4);
        reorder_cpy(down.data(), w_down_exps.data() + e * down_src, down_src, intermediate_size, 4);

        u8* ch0 = w_ptr_begin + w_exp_offset + e * expert_bytes;
        u8* ch1 = ch0 + channel_bytes;
        split_channels(ch0, ch1, gate_up.data(), gate_up.size());
        split_channels(ch0, ch1, down.data(), down.size());
        assert(ch0 == w_ptr_begin + w_exp_offset + e * expert_bytes + channel_bytes);
    }
}

buffer<bf16> decoding_layer::operator()(buffer<bf16>& input) {
    // the KV cache is full: the new token has no row to go to (sliding layers wrap)
    assert(is_swa || this->current_context_length < MAX_L);
    // G4_TIME_HOST=1: print where one call's host time goes (microseconds)
    static const bool time_host = std::getenv("G4_TIME_HOST") != nullptr;
    using clk = std::chrono::steady_clock;
    auto t = [](clk::time_point a, clk::time_point b) { return (long)std::chrono::duration_cast<std::chrono::microseconds>(b - a).count(); };
    clk::time_point t0 = clk::now();

    // Only the layer input goes in and the output comes back; weights, norms and
    // the KV cache stay on the device (the RoPE table: _set_rope_weights).
    memcpy(this->hidden_states_buffer.data(), input.data(), D * sizeof(bf16));
    this->hidden_states_buffer.sync_to_device();
    clk::time_point t1 = clk::now();
    // anything but completed (e.g. a timeout) means the output is not this
    // call's result (the host test counts these)
    ert_cmd_state state = this->layer_app(hidden_states_buffer, all_proj_weight_buffer, rms_weights_buffer, rope_rms_buffer, kv_cache);
    this->last_call_completed = (state == ERT_CMD_STATE_COMPLETED);
    clk::time_point t2 = clk::now();
    this->hidden_states_buffer.sync_from_device();
    clk::time_point t3 = clk::now();
    this->set_context_length(this->current_context_length + 1);
    clk::time_point t4 = clk::now();
    if (time_host) {
        std::cout << "host us: x in " << t(t0, t1) << ", NPU run (+ setup) " << t(t1, t2)
                  << ", y out " << t(t2, t3) << ", new sequence " << t(t3, t4) << std::endl;
    }
    return this->hidden_states_buffer;
}

float decoding_layer::bench(buffer<bf16>& input, int calls, int ctx) {
    this->set_context_length(ctx);
    memcpy(this->hidden_states_buffer.data(), input.data(), D * sizeof(bf16));
    this->hidden_states_buffer.sync_to_device();
    xrt::runlist rl = this->layer_app_mgr->create_runlist();
    for (int i = 0; i < calls; i++){
        rl.add(this->layer_app.create_run(hidden_states_buffer, all_proj_weight_buffer, rms_weights_buffer, rope_rms_buffer, kv_cache));
    }
    time_utils::time_point start = time_utils::now();
    rl.execute();
    rl.wait();
    this->hidden_states_buffer.sync_from_device();
    time_utils::time_point end = time_utils::now();
    time_utils::time_with_unit total_ms = time_utils::duration_ms(start, end);
    return total_ms.first / calls;
}

// [cos DH/2 | sin DH/2 | ...] of position pos; past RoPE_DIM / 2 cos 1, sin 0
void decoding_layer::_set_rope_weights(int pos){
    bf16* w_rope_ptr = this->rope_rms_buffer.data();
    for (int i = 0; i < DH / 2; i++){
        const double angle = i < RoPE_DIM / 2 ? (double)rope_freqs[i] * pos : 0.0;
        w_rope_ptr[i] = bf16((float)std::cos(angle));
        w_rope_ptr[i + DH / 2] = bf16((float)std::sin(angle));
    }
    this->rope_rms_buffer.sync_to_device();
}

void decoding_layer::set_context_length(int L){
    this->current_context_length = L;
    // A full global cache (L == MAX_L tokens) has no next call to prepare: that
    // call would write row L, past the cache. operator() refuses to run then.
    if (!is_swa && L >= MAX_L) return;
    this->_gen_sequence(this->layer_app.seq(), L + 1);
    this->_set_rope_weights(L);
}

/// The run sequence of one call with L tokens (the new one included).
void decoding_layer::_gen_sequence(npu_sequence* seq, int L) {
    constexpr size_t CT_lock_address_base = 0x000001F000;
    constexpr int proj_rtp_lock_id = 6;
    constexpr int router_shimtile_configure_ready_lock = 10;   // expert BDs written, safe to push expert tasks
    assert(L > 0);
    seq->clear_cmds();

    for (int i = 0; i < 16; i++){
        seq->rtp_write(proj_tiles[i], proj_swa_address, is_swa ? 1 : 0);
        seq->rtp_write(proj_tiles[i], CT_lock_address_base + 16 * proj_rtp_lock_id, 1); // set lock to 1
    }
    // attention length: global kvbfp tiles receive per-slice (tail << 24) | nblk,
    // sliding tiles receive the last window length
    const auto kvbfp_plan = gemma4_kvbfp::slice_plan((uint32_t)L, (uint32_t)num_kv_heads, (uint32_t)MAX_L);
    for (int s = 0; s < 4; s++) {
        seq->rtp_write(get_tile(attn_kvbfp_rc[s][0], attn_kvbfp_rc[s][1]), l_kvbfp_address[s], kvbfp_plan[s].ctl);
    }
    const uint32_t swa_len = (uint32_t)std::min(L, window);
    for (int i = 0; i < 2; i++) {
        seq->rtp_write(get_tile(swa_attn_qk_rc[i][0], swa_attn_qk_rc[i][1]), swa_l_qk_address[i], swa_len);
        seq->rtp_write(get_tile(swa_attn_kv_rc[i][0], swa_attn_kv_rc[i][1]), swa_l_kv_address[i], swa_len);
    }
    // rms: [0] is_swa, [1] the layer scalar's bf16 bits
    const npu_tiles rms_tile = get_tile(rms_rc[0], rms_rc[1]);
    uint16_t scalar_bits;
    memcpy(&scalar_bits, &layer_scalar, sizeof(scalar_bits));
    seq->rtp_write(rms_tile, rms_swa_address, is_swa ? 1 : 0);
    seq->rtp_write(rms_tile, rms_swa_address + 4, (uint32_t)scalar_bits);

    // router: which layer this is (it keeps one expert weight base address per
    // layer) and the per-expert scales, one fp32 RTP write each. The router
    // reads them only after its logits; the previous call is done with them.
    const npu_tiles router_CT = get_tile(router_rc[0], router_rc[1]);
    seq->rtp_write(router_CT, router_layer_address, (uint32_t)layer_idx);
    for (int e = 0; e < num_experts; e++) {
        uint32_t bits;
        memcpy(&bits, &expert_scale[e], sizeof(bits));
        seq->rtp_write(router_CT, router_scale_address + 4 * e, bits);
    }

    _send_hidden_states(seq);
    _send_rope_rms_weights(seq);
    _send_rms_weights(seq);
    // router weights early: IT5 streams them while attention runs
    _send_router_weights(seq);

    // receive y
    seq->npu_dma_memcpy_nd(
        sizeof(bf16),
        xy_arg_idx,
        S2MM,
        xyr_tile,
        bd_10,
        it_channel_0,
        {0, 0, 0, 0},
        {1, 1, 1, (uint32_t)D},
        {0, 0, 0, 1},
        -1, 0, true
    );

    // attention: the new K/V row's receive BDs first, then q/k(/v)
    const int kv_row_new = kv_row(L - 1);
    _receive_kv_cache(seq, kv_row_new);
    _move_weights_q4k(seq, DQ + DK + DV, D, w_qkv_offset);
    _wait_kv_cache(seq);
    _move_kv_cache(seq, attn_length(L));
    _move_weights_q4k(seq, D_PAD, DQ, w_o_offset);

    // Routed expert weight BDs on shim 0, 1, 6, 7: one linear BD per channel,
    // 4 / 5 for round 0 and 12 / 13 for round 1 (SHIM_X_expert_BD_ID in the
    // kernels). Written here but not started; the router CT patches in the chosen
    // expert's address and starts them with control packets.
    for (int i = 0; i < 4; i++) {
        setup_expert_q4k(seq, i, 4);
        setup_expert_q4k(seq, i, 12);
    }

    // dense MLP up/gate, then down (down's last round pushed but not yet waited for)
    _move_weights_q4k(seq, 2 * dense_size, D, w_up_offset);
    _move_weights_q4k(seq, D_PAD, dense_size, w_down_offset, false);

    // Tell the router the expert BDs are ready. Only now: the router pushes the
    // routed-expert weight tasks onto the same shim queues (0, 1, 6, 7) as the
    // dense MLP's, behind them.
    seq->npu_maskwrite(router_CT, 0x32038, 0x1, 0x1);
    seq->rtp_write(router_CT, CT_lock_address_base + 16 * router_shimtile_configure_ready_lock, 1); // set lock to 1
    _wait_proj_weights(seq);

    // wait for y
    seq->npu_dma_wait(xyr_tile, S2MM, it_channel_0);
    seq->cmds2seq();
}

void decoding_layer::_send_hidden_states(npu_sequence* seq){
    // x, D_PAD long (rms takes D_PAD per fill; the tail is 0)
    seq->npu_dma_memcpy_nd(
        sizeof(bf16),
        xy_arg_idx,
        MM2S,
        xyr_tile,
        bd_0,
        it_channel_0,
        {0, 0, 0, 0},
        {1, 1, 1, (uint32_t)D_PAD},
        {0, 0, 0, 1},
        20, 0, true, aggressive_cache   // it1_pkt_id.to_rms
    );
    seq->npu_dma_wait(xyr_tile, MM2S, it_channel_0);
}

void decoding_layer::_send_rope_rms_weights(npu_sequence* seq){
    // sliding RoPE on IT3 MM2S 1, global RoPE on MM2S 0 (both it1_pkt_id.to_rope)
    const npu_it_channel ch = is_swa ? it_channel_1 : it_channel_0;
    seq->npu_dma_memcpy_nd(
        sizeof(bf16),
        w_rope_rms_arg_idx,
        MM2S,
        xyr_tile,
        bd_4,
        ch,
        {0, 0, 0, 0},
        {1, 1, 1, (uint32_t)(3 * DH)},
        {0, 0, 0, 1},
        21, 0, true, no_cache
    );
    seq->npu_dma_wait(xyr_tile, MM2S, ch);
}

void decoding_layer::_send_rms_weights(npu_sequence* seq){
    // the 7 norm vectors, one rms fill each
    seq->npu_dma_memcpy_nd(
        sizeof(bf16),
        w_rms_arg_idx,
        MM2S,
        xyr_tile,
        bd_1,
        it_channel_1,
        {0, 0, 0, 0},
        {1, 1, 1, (uint32_t)(NUM_NORMS * D)},
        {0, 0, 0, 1},
        20, 0, false, aggressive_cache  // it1_pkt_id.to_rms
    );
}

void decoding_layer::_send_router_weights(npu_sequence* seq){
    // stored in read order (load_weights): one straight read per half, circuit
    // flows IT5 MM2S 0 -> router, MM2S 1 -> router helper
    const uint32_t half = (uint32_t)(num_experts / 2) * D;
    for (int h = 0; h < 2; h++) {
        seq->npu_dma_memcpy_nd(
            sizeof(bf16),
            w_rms_arg_idx,
            MM2S,
            router_w_tile,
            h == 0 ? bd_12 : bd_13,
            h == 0 ? it_channel_0 : it_channel_1,
            {0, 0, 0, (uint32_t)router_w_offset[h]},
            {1, 1, 1, half},
            {0, 0, 0, 1},
            -1, 0, false, aggressive_cache
        );
    }
}

void decoding_layer::_receive_kv_cache(npu_sequence* seq, const int row){
    // RoPE (global: IT2 S2MM 0) sends num_kv_heads packed 520-bf16 kvbfp records;
    // SWA RoPE (IT2 S2MM 1) sends the new token's BF16 K row then V row.
    if (!is_swa) {
        const uint32_t blk = (uint32_t)row / gemma4_kvbfp::BLOCK_TOKENS;
        const uint32_t slot = (uint32_t)row % gemma4_kvbfp::BLOCK_TOKENS;
        const uint32_t hstride = (uint32_t)gemma4_kvbfp::head_stride_bf16((uint32_t)MAX_L);
        for (int h = 0; h < num_kv_heads; h++) {
            const uint32_t dst_off = (uint32_t)h * hstride + blk * gemma4_kvbfp::BLOCK_BF16 + slot * 4;
            seq->npu_dma_memcpy_nd(
                sizeof(bf16),
                kv_cache_arg_idx,
                S2MM,
                kv_in_tile,
                npu_bd_id(bd_0 + h),
                it_channel_0,
                {0, 0, 0, dst_off},
                {1, 1, gemma4_kvbfp::CHUNKS_PER_RECORD, 4},
                {0, 0, 32, 1},
                -1, 0, true
            );
        }
        return;
    }
    const npu_it_channel ch = it_channel_1;
    const uint32_t row_offset = (uint32_t)((size_t)row * DK);
    const uint32_t v_offset = (uint32_t)(kv_cache_size / 2);
    for (int kv = 0; kv < 2; kv++) {
        seq->npu_dma_memcpy_nd(
            sizeof(bf16),
            kv_cache_arg_idx,
            S2MM,
            kv_in_tile,
            kv == 0 ? bd_0 : bd_1,
            ch,
            {0, 0, 0, row_offset + (kv == 0 ? 0 : v_offset)},
            {1, 1, 1, (uint32_t)DK},
            {0, 0, 0, 1},
            -1, 0, true
        );
    }
}

void decoding_layer::_wait_kv_cache(npu_sequence* seq){
    if (!is_swa) {
        for (int h = 0; h < num_kv_heads; h++) {
            seq->npu_dma_wait(kv_in_tile, S2MM, it_channel_0);
        }
        return;
    }
    seq->npu_dma_wait(kv_in_tile, S2MM, it_channel_1);
    seq->npu_dma_wait(kv_in_tile, S2MM, it_channel_1);
}

void decoding_layer::_move_kv_cache(npu_sequence* seq, const int L){
    if (!is_swa) {
        // Four linear kvbfp block streams: head 0 halves on IT2 MM2S 0/1 (pkt 12),
        // head 1 halves on IT4 MM2S 0/1 (pkt 16).
        const auto plan = gemma4_kvbfp::slice_plan((uint32_t)L, (uint32_t)num_kv_heads, (uint32_t)MAX_L);
        const npu_tiles tiles[4] = {kv_out_tile_global, kv_out_tile_global, kv_out_tile_swa, kv_out_tile_swa};
        const npu_bd_id bds[4] = {bd_8, bd_9, bd_8, bd_9};
        const npu_it_channel chs[4] = {it_channel_0, it_channel_1, it_channel_0, it_channel_1};
        const int pkts[4] = {12, 12, 16, 16};
        for (int s = 0; s < 4; s++) {
            if (plan[s].len_bf16 == 0) continue;
            seq->npu_dma_memcpy_nd(
                sizeof(bf16),
                kv_cache_arg_idx,
                MM2S,
                tiles[s],
                bds[s],
                chs[s],
                {0, 0, 0, plan[s].offset_bf16},
                {1, 1, 1, plan[s].len_bf16},
                {0, 0, 0, 1},
                pkts[s], 0, true, aggressive_cache
            );
        }
        for (int s = 0; s < 4; s++) {
            if (plan[s].len_bf16 == 0) continue;
            seq->npu_dma_wait(tiles[s], MM2S, chs[s]);
        }
        return;
    }
    // K on channel 0, V on channel 1, whole 16-row chunks from row 0 (a sliding
    // ring is read in row order: attention does not care about key order)
    const int L_padded = (L + L_CHUNK - 1) / L_CHUNK * L_CHUNK;
    assert(L_padded <= kv_rows);
    const uint32_t data2move = (uint32_t)((size_t)L_padded * DK);
    const uint32_t v_offset = (uint32_t)(kv_cache_size / 2);
    const int pkt_id = is_swa ? 13 : 12;
    const npu_tiles src_tile = is_swa ? kv_out_tile_swa : kv_out_tile_global;
    for (int kv = 0; kv < 2; kv++) {
        seq->npu_dma_memcpy_nd(
            sizeof(bf16),
            kv_cache_arg_idx,
            MM2S,
            src_tile,
            kv == 0 ? bd_8 : bd_9,
            kv == 0 ? it_channel_0 : it_channel_1,
            {0, 0, 0, kv == 0 ? 0u : v_offset},
            {1, 1, 1, data2move},
            {0, 0, 0, 1},
            pkt_id, 0, false, aggressive_cache
        );
    }
}

/// One routed expert's weight BDs on proj shim `col` (0-3): channel 0 gets BD
/// bd_id, channel 1 BD bd_id + 1, each one linear read of half an expert (see
/// _load_moe_weights). Points at expert 0; the router patches in the chosen
/// expert's address and pushes the BDs onto the queues.
void decoding_layer::setup_expert_q4k(npu_sequence* seq, int col, int bd_id){
    const uint32_t channel_bytes = (uint32_t)(expert_bytes / 2);
    // must match the kernel's packet ids (not shared through a header)
    constexpr uint32_t SHIM_6_CONTROL_RES_PKT = 30;
    for (int ch = 0; ch < 2; ch++) {
        seq->npu_dma_memcpy_nd(
            sizeof(uint8_t),
            w_proj_arg_idx,
            MM2S,
            mvm_tiles[col],
            npu_bd_id(bd_id + ch),
            ch == 0 ? it_channel_0 : it_channel_1,
            {0, 0, 0, (uint32_t)(w_exp_offset + (size_t)ch * channel_bytes)},
            {1, 1, 1, channel_bytes},
            {0, 0, 0, 1},
            -1, 0, false,
            aggressive_cache,
            SHIM_6_CONTROL_RES_PKT, false
        );
    }
}

void decoding_layer::_move_weights_q4k(npu_sequence* seq, const size_t Dout, const size_t Din, const size_t w_offset, bool wait_last_round){
    const int m = 32;
    const int k = 256;
    const uint32_t columns = 4;
    const uint32_t elems = m * k;
    const uint32_t a_block_size = elems*37 / 64 / sizeof(bf16);
    const uint32_t blocks_per_row = Din / k;
    const uint32_t cores = columns * 4;
    assert(Dout / m / cores > 0);
    assert(Dout % (m * cores) == 0);
    for (size_t round = 0; round < Dout / m / cores; round++){
        uint32_t bd_offset = (round % 2) * 8;
        for (uint32_t col = 0; col < columns; col++){
            seq->npu_dma_memcpy_nd(
                sizeof(bf16),
                w_proj_arg_idx,
                MM2S,
                mvm_tiles[col],
                npu_bd_id(bd_1 + bd_offset),
                it_channel_0,
                {0, 0, 0, (uint32_t)((round * cores + col * 4) * a_block_size * blocks_per_row + (uint32_t)(w_offset / sizeof(bf16)))},
                {1, 1, 1, 2 * blocks_per_row * a_block_size},
                {0, 0, 0, 1},
                -1, 0, true, aggressive_cache
            );
            seq->npu_dma_memcpy_nd(
                sizeof(bf16),
                w_proj_arg_idx,
                MM2S,
                mvm_tiles[col],
                npu_bd_id(bd_2 + bd_offset),
                it_channel_1,
                {0, 0, 0, (uint32_t)((round * cores + col * 4 + 2) * a_block_size * blocks_per_row + (uint32_t)(w_offset / sizeof(bf16)))},
                {1, 1, 1, 2 * blocks_per_row * a_block_size},
                {0, 0, 0, 1},
                -1, 0, true, aggressive_cache
            );
        }
        if (round > 0){
            _wait_proj_weights(seq);
        }
    }
    if (wait_last_round) {
        _wait_proj_weights(seq);
    }
}

/// Wait for one weight task on both channels of each proj shim (0, 1, 6, 7).
void decoding_layer::_wait_proj_weights(npu_sequence* seq){
    for (uint32_t col = 0; col < 4; col++){
        seq->npu_dma_wait(mvm_tiles[col], MM2S, it_channel_0);
        seq->npu_dma_wait(mvm_tiles[col], MM2S, it_channel_1);
    }
}

buffer<bf16> decoding_layer::get_k_cache(int pos){
    this->kv_cache.sync_from_device();
    buffer<bf16> row(DK);
    if (!is_swa) {
        gemma4_kvbfp::unpack_token(this->kv_cache.data(), (uint32_t)MAX_L, (uint32_t)num_kv_heads, (uint32_t)DH, (size_t)pos, row.data(), nullptr);
        return row;
    }
    memcpy(row.data(), this->kv_cache.data() + (size_t)kv_row(pos) * DK, DK * sizeof(bf16));
    return row;
}

buffer<bf16> decoding_layer::get_v_cache(int pos){
    this->kv_cache.sync_from_device();
    buffer<bf16> row(DK);
    if (!is_swa) {
        gemma4_kvbfp::unpack_token(this->kv_cache.data(), (uint32_t)MAX_L, (uint32_t)num_kv_heads, (uint32_t)DH, (size_t)pos, nullptr, row.data());
        return row;
    }
    memcpy(row.data(), this->kv_cache.data() + kv_cache_size / 2 + (size_t)kv_row(pos) * DK, DK * sizeof(bf16));
    return row;
}
