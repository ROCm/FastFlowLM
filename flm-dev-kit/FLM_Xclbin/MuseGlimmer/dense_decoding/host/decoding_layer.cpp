// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#include "decoding_layer.hpp"

#include <iostream>

#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>

using namespace muse_glimmer;

decoding_layer::decoding_layer(npu_app_manager* app_mgr, const std::string& xclbin_path, int max_l)
    : app_mgr(app_mgr), MAX_L(max_l) {
    assert(MAX_L % L_CHUNK == 0);
    this->app = this->app_mgr->create_app();
    kv_rows = (size_t)MAX_L + L_CHUNK;
    kv_col_half = kv_rows * kv_col_row;

    _read_rtp_addresses(xclbin_path);

    x_buffer = app.create_bo_buffer<bf16>(D);
    proj_buffer = app.create_bo_buffer<u8>(PROJ_BYTES);
    rms_buffer = app.create_bo_buffer<bf16>(4 * D);
    rope_buffer = app.create_bo_buffer<bf16>(ROPE_DIM + 2 * DH);
    kv_cache = app.create_bo_buffer<bf16>(4 * kv_col_half);
    kv_cache.memset((bf16)0.0f);
    kv_cache.sync_to_device();

    // fp32 inverse frequencies theta^(-2i / DH), as the reference
    inv_freq = buffer<float>(ROPE_DIM / 2);
    for (int i = 0; i < ROPE_DIM / 2; i++) {
        inv_freq[i] = (float)(1.0 / std::pow(ROPE_THETA, (2.0 * i) / ROPE_DIM));
    }
}

void decoding_layer::_read_rtp_addresses(const std::string& xclbin_path) {
    std::filesystem::path rtp_path = std::filesystem::path(xclbin_path).parent_path() / "rtp_addresses.txt";
    std::ifstream file(rtp_path);
    if (!file.is_open()) {
        header_print("error", "Cannot open " << rtp_path.string());
        exit(1);
    }
    std::map<std::string, uint32_t> addr;
    std::string name;
    uint32_t value;
    while (file >> name >> value) addr[name] = value;
    auto lookup = [&](const std::string& key) {
        if (addr.count(key) == 0) {
            header_print("error", key << " not in " << rtp_path.string());
            exit(1);
        }
        return addr[key];
    };
    auto rc = [](const int t[2]) { return std::to_string(t[0]) + "_" + std::to_string(t[1]); };
    for (int i = 0; i < attn_cus; i++) {
        l_qk_address[i] = lookup("RTP_L_attn_qk_core_" + rc(attn_qk_rc[i]));
        l_kv_address[i] = lookup("RTP_L_attn_kv_core_" + rc(attn_kv_rc[i]));
    }
}

static void read_file(const std::string& path, void* dst, size_t bytes) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f.is_open()) {
        header_print("error", "Cannot open " << path);
        exit(1);
    }
    if ((size_t)f.tellg() != bytes) {
        header_print("error", path << ": " << (size_t)f.tellg() << " bytes, expected " << bytes);
        exit(1);
    }
    f.seekg(0);
    f.read(reinterpret_cast<char*>(dst), bytes);
}

void decoding_layer::load_raw(const std::string& dir) {
    read_file(dir + "/proj.bin", proj_buffer.data(), PROJ_BYTES);
    read_file(dir + "/rms.bin", rms_buffer.data(), 4 * D * sizeof(bf16));
    read_file(dir + "/qk_norm.bin", rope_buffer.data() + ROPE_DIM, 2 * DH * sizeof(bf16));
    proj_buffer.sync_to_device();
    rms_buffer.sync_to_device();
    _set_rope(0);
}

void decoding_layer::set_layer_kind(bool is_sliding) {
    sliding = is_sliding;
    set_context_length(current_context_length);
}

void decoding_layer::_set_rope(int pos) {
    bf16* r = rope_buffer.data();
    for (int i = 0; i < ROPE_DIM / 2; i++) {
        // global layers have no RoPE: the identity rotation
        r[i] = bf16(sliding ? std::cos(inv_freq[i] * (float)pos) : 1.0f);
        r[i + ROPE_DIM / 2] = bf16(sliding ? std::sin(inv_freq[i] * (float)pos) : 0.0f);
    }
    rope_buffer.sync_to_device();
}

void decoding_layer::set_context_length(int L) {
    assert(L >= 0 && L < MAX_L);
    current_context_length = L;
    _gen_sequence(app.seq(), L + 1);
    _set_rope(L);
}

ert_cmd_state decoding_layer::step(const bf16* x, bf16* out, unsigned timeout_ms) {
    memcpy(x_buffer.data(), x, D * sizeof(bf16));
    x_buffer.sync_to_device();
    // kept as a member: on a timeout the run must outlive this call
    last_run = app.create_run(x_buffer, proj_buffer, rms_buffer, rope_buffer, kv_cache);
    last_run.start();
    ert_cmd_state state;
    try {
        state = last_run.wait(std::chrono::milliseconds(timeout_ms));
    } catch (const std::exception& e) {
        // e.g. "qds_device::wait() unexpected command state" after a device
        // timeout: the run can be left in NEW / RUNNING, and freeing a busy
        // run aborts in XRT, so the caller holds the context and exits
        std::cerr << "[error] run wait threw: " << e.what() << std::endl;
        state = ERT_CMD_STATE_ABORT;
    }
    if (state != ERT_CMD_STATE_COMPLETED) {
        // never free a run the device may still own: move it to the heap and
        // leak it (FLM_DLL npu_utils/runtime_wait.hpp release_failed_run)
        (void)new xrt::run(std::move(last_run));
        return state;
    }
    x_buffer.sync_from_device();
    memcpy(out, x_buffer.data(), D * sizeof(bf16));
    kv_cache.sync_from_device();
    if (current_context_length + 1 < MAX_L) set_context_length(current_context_length + 1);
    return state;
}

float decoding_layer::bench(int calls, int ctx, unsigned timeout_ms) {
    set_context_length(ctx);
    last_runlist = app_mgr->create_runlist();
    xrt::runlist& rl = last_runlist;
    for (int i = 0; i < calls; i++) {
        rl.add(app.create_run(x_buffer, proj_buffer, rms_buffer, rope_buffer, kv_cache));
    }
    time_utils::time_point start = time_utils::now();
    rl.execute();
    try {
        if (rl.wait(std::chrono::milliseconds(timeout_ms)) == std::cv_status::timeout) return -1.0f;
    } catch (const std::exception& e) {
        std::cerr << "[error] runlist wait threw: " << e.what() << std::endl;
        return -1.0f;
    }
    time_utils::time_point end = time_utils::now();
    return time_utils::duration_ms(start, end).first / calls;
}

void decoding_layer::fill_kv(const bf16* k_rows, const bf16* v_rows, int n) {
    assert(n <= MAX_L);
    for (int j = 0; j < n; j++) {
        for (int col = 0; col < attn_cols; col++) {
            const size_t src = (size_t)j * DK + col * kv_col_row;
            memcpy(kv_cache.data() + kv_block(col, 0) * kv_col_half + (size_t)j * kv_col_row, k_rows + src, kv_col_row * sizeof(bf16));
            memcpy(kv_cache.data() + kv_block(col, 1) * kv_col_half + (size_t)j * kv_col_row, v_rows + src, kv_col_row * sizeof(bf16));
        }
    }
    kv_cache.sync_to_device();
}

void decoding_layer::get_kv_row(int idx, bf16* k, bf16* v) {
    for (int col = 0; col < attn_cols; col++) {
        memcpy(k + col * kv_col_row, kv_cache.data() + kv_block(col, 0) * kv_col_half + (size_t)idx * kv_col_row, kv_col_row * sizeof(bf16));
        memcpy(v + col * kv_col_row, kv_cache.data() + kv_block(col, 1) * kv_col_half + (size_t)idx * kv_col_row, kv_col_row * sizeof(bf16));
    }
}

/// L = tokens after this call (the new token is row L - 1). Sliding layers see
/// the last SLIDING_WINDOW tokens: rows [first_row, L), L_attn of them; the
/// attention tiles get L_attn as their context length and the KV read starts
/// at first_row. Global layers: first_row 0, L_attn = L.
void decoding_layer::_gen_sequence(npu_sequence* seq, int L) {
    assert(L > 0 && L <= MAX_L);
    const int first_row = (sliding && window_on) ? L - std::min(L, SLIDING_WINDOW) : 0;
    const int L_attn = L - first_row;
    seq->clear_cmds();

    for (int i = 0; i < attn_cus; i++) {
        seq->rtp_write(get_tile(attn_qk_rc[i][0], attn_qk_rc[i][1]), l_qk_address[i], L_attn);
        seq->rtp_write(get_tile(attn_kv_rc[i][0], attn_kv_rc[i][1]), l_kv_address[i], L_attn);
    }

    // x (packet 0: rms tile)
    seq->npu_dma_memcpy_nd(sizeof(bf16), xy_arg_idx, MM2S, xyr_tile, bd_0, it_channel_0,
        {0, 0, 0, 0}, {1, 1, 1, (uint32_t)D}, {0, 0, 0, 1}, 0, 0, false, aggressive_cache);
    // [input | post_attention | pre_feedforward | post_feedforward] norms; the rms
    // tile takes one D at a time, the last one after the MLP: not waited on here
    // (packet 1, it1_pkt_id.w_to_rms in iron/constants.py)
    seq->npu_dma_memcpy_nd(sizeof(bf16), w_rms_arg_idx, MM2S, xyr_tile, bd_1, it_channel_1,
        {0, 0, 0, 0}, {1, 1, 1, (uint32_t)(4 * D)}, {0, 0, 0, 1}, 1, 0, false, aggressive_cache);
    // cos | sin | q_norm | k_norm (packet 1: RoPE tile)
    seq->npu_dma_memcpy_nd(sizeof(bf16), w_rope_arg_idx, MM2S, xyr_tile, bd_2, it_channel_0,
        {0, 0, 0, 0}, {1, 1, 1, (uint32_t)(ROPE_DIM + 2 * DH)}, {0, 0, 0, 1}, 1, 0, true, no_cache);
    seq->npu_dma_wait(xyr_tile, MM2S, it_channel_0);

    // the layer output
    seq->npu_dma_memcpy_nd(sizeof(bf16), xy_arg_idx, S2MM, xyr_tile, bd_10, it_channel_1,
        {0, 0, 0, 0}, {1, 1, 1, (uint32_t)D}, {0, 0, 0, 1}, -1, 0, true);

    _receive_kv_cache(seq, L);
    _move_weights_q4k(seq, PHASE1_ROWS, D, OFF_PHASE1);   // k dup, v dup, q, gate
    _move_kv_cache(seq, first_row, L_attn);
    _move_weights_q4k(seq, D, DQ, OFF_O);
    _move_weights_q4k(seq, 2 * (size_t)INTERMEDIATE, D, OFF_UP_GATE);
    _move_weights_q4k(seq, D, INTERMEDIATE, OFF_DOWN);

    seq->npu_dma_wait(xyr_tile, S2MM, it_channel_1);
    seq->cmds2seq();
}

void decoding_layer::_receive_kv_cache(npu_sequence* seq, int L) {
    // RoPE sends the new K through shim 3 and V through shim 4, as two halves
    // (column 0's dup heads, then column 1's): BD 0 = col 0, BD 1 = col 1, row L - 1
    const uint32_t row_offset = (uint32_t)((L - 1) * kv_col_row);
    for (int kv = 0; kv < 2; kv++) {
        for (int col = 0; col < attn_cols; col++) {
            const uint32_t block_offset = (uint32_t)(kv_block(col, kv) * kv_col_half);
            seq->npu_dma_memcpy_nd(sizeof(bf16), kv_cache_arg_idx, S2MM, kv_write_shim[kv], npu_bd_id(col), it_channel_0,
                {0, 0, 0, block_offset + row_offset}, {1, 1, 1, (uint32_t)kv_col_row}, {0, 0, 0, 1}, -1, 0, true);
        }
    }
}

void decoding_layer::_move_kv_cache(npu_sequence* seq, int first_row, int L_attn) {
    // each column's shim reads its K block (channel 0) and V block (channel 1),
    // rows [first_row, first_row + L_attn rounded up to 16); the reads start
    // once the new row's writes are done (K: shim 3, V: shim 4)
    const int padded = (L_attn + L_CHUNK - 1) / L_CHUNK * L_CHUNK;
    assert((size_t)(first_row + padded) <= kv_rows);
    const npu_bd_id read_bd[2] = {bd_4, bd_5};
    for (int kv = 0; kv < 2; kv++) {
        for (int col = 0; col < attn_cols; col++) {
            seq->npu_dma_wait(kv_write_shim[kv], S2MM, it_channel_0);
        }
        for (int col = 0; col < attn_cols; col++) {
            seq->npu_dma_memcpy_nd(sizeof(bf16), kv_cache_arg_idx, MM2S, attn_shims[col], read_bd[kv],
                kv == 0 ? it_channel_0 : it_channel_1,
                {0, 0, 0, (uint32_t)(kv_block(col, kv) * kv_col_half + (size_t)first_row * kv_col_row)},
                {1, 1, 1, (uint32_t)(padded * kv_col_row)}, {0, 0, 0, 1}, -1, 0, false, aggressive_cache);
        }
    }
}

/// One round = 16 proj cores x 32 rows. Per round and proj shim (cols 0, 1, 6, 7)
/// channel 0 streams row blocks round * 16 + col * 4 + {0, 1}, channel 1 + {2, 3}
/// (the reordered pair = one contiguous range of 2 * blocks_per_row blocks).
void decoding_layer::_move_weights_q4k(npu_sequence* seq, size_t Dout, size_t Din, size_t w_offset) {
    const uint32_t a_block_size = 4736 / sizeof(bf16);
    const uint32_t blocks_per_row = Din / 256;
    const uint32_t cores = 16;
    assert(Dout % (32 * cores) == 0);
    assert(Din % 256 == 0);
    for (size_t round = 0; round < Dout / 32 / cores; round++) {
        const uint32_t bd_offset = (round % 2) * 8;
        for (uint32_t col = 0; col < 4; col++) {
            for (uint32_t ch = 0; ch < 2; ch++) {
                const size_t off = (round * cores + col * 4 + 2 * ch) * (size_t)a_block_size * blocks_per_row + w_offset / sizeof(bf16);
                assert(off < (1ull << 32));
                seq->npu_dma_memcpy_nd(sizeof(bf16), w_proj_arg_idx, MM2S, mvm_tiles[col],
                    npu_bd_id((ch == 0 ? bd_1 : bd_2) + bd_offset), ch == 0 ? it_channel_0 : it_channel_1,
                    {0, 0, 0, (uint32_t)off}, {1, 1, 1, 2 * blocks_per_row * a_block_size}, {0, 0, 0, 1},
                    -1, 0, true, aggressive_cache);
            }
        }
        if (round > 0) _wait_proj_weights(seq);
    }
    _wait_proj_weights(seq);
}

void decoding_layer::_wait_proj_weights(npu_sequence* seq) {
    for (uint32_t col = 0; col < 4; col++) {
        seq->npu_dma_wait(mvm_tiles[col], MM2S, it_channel_0);
        seq->npu_dma_wait(mvm_tiles[col], MM2S, it_channel_1);
    }
}
