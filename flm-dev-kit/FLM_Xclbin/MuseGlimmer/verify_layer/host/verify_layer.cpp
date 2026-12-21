// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#include "verify_layer.hpp"

#include <iostream>

#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>

using namespace muse_glimmer;

verify_layer::verify_layer(npu_app_manager* app_mgr, const std::string& xclbin_path, int max_l)
    : app_mgr(app_mgr), MAX_L(max_l) {
    assert(MAX_L % L_CHUNK == 0);
    this->app = this->app_mgr->create_app();
    kv_rows = (size_t)MAX_L + L_CHUNK;
    kv_col_half = kv_rows * kv_col_row;

    _read_rtp_addresses(xclbin_path);

    x_buffer = app.create_bo_buffer<bf16>(2 * (size_t)L_ROWS * D);
    proj_buffer = app.create_bo_buffer<u8>(PROJ_BYTES);
    rms_buffer = app.create_bo_buffer<bf16>(4 * D);
    rope_buffer = app.create_bo_buffer<bf16>(L_ROWS * ROPE_DIM + 2 * DH);
    kv_cache = app.create_bo_buffer<bf16>(4 * kv_col_half);
    kv_cache.memset((bf16)0.0f);
    kv_cache.sync_to_device();

    // fp32 inverse frequencies theta^(-2i / DH), as the reference
    inv_freq = buffer<float>(ROPE_DIM / 2);
    for (int i = 0; i < ROPE_DIM / 2; i++) {
        inv_freq[i] = (float)(1.0 / std::pow(ROPE_THETA, (2.0 * i) / ROPE_DIM));
    }
}

void verify_layer::_read_rtp_addresses(const std::string& xclbin_path) {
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

void verify_layer::load_raw(const std::string& dir) {
    read_file(dir + "/proj.bin", proj_buffer.data(), PROJ_BYTES);
    read_file(dir + "/rms.bin", rms_buffer.data(), 4 * D * sizeof(bf16));
    // q_norm | k_norm sit after the per-row cos/sin pairs
    read_file(dir + "/qk_norm.bin", rope_buffer.data() + L_ROWS * ROPE_DIM, 2 * DH * sizeof(bf16));
    proj_buffer.sync_to_device();
    rms_buffer.sync_to_device();
    _set_rope(0);
}

void verify_layer::set_layer_kind(bool is_sliding) {
    sliding = is_sliding;
    set_context_length(P_cached);
}

/// Row t's cos | sin pair, for position P + t. Global layers have no RoPE:
/// the identity rotation.
void verify_layer::_set_rope(int P) {
    for (int t = 0; t < L_ROWS; t++) {
        bf16* r = rope_buffer.data() + t * ROPE_DIM;
        const float pos = (float)(P + t);
        for (int i = 0; i < ROPE_DIM / 2; i++) {
            r[i] = bf16(sliding ? std::cos(inv_freq[i] * pos) : 1.0f);
            r[i + ROPE_DIM / 2] = bf16(sliding ? std::sin(inv_freq[i] * pos) : 0.0f);
        }
    }
    rope_buffer.sync_to_device();
}

void verify_layer::set_context_length(int P) {
    assert(P >= 0 && P + L_ROWS <= MAX_L);
    P_cached = P;
    _gen_sequence(app.seq(), P);
    _set_rope(P);
}

uint32_t verify_layer::attn_word(int P, bool is_sliding, bool front_mask, int* s0_out) {
    // Row t sits at position P + t. On a sliding layer it sees keys
    // [P + t - (W - 1), P + t]. The replay streams from the first row any row
    // needs, s0 = max(0, P - (W - 1)), and row t masks the streamed keys before
    // its own window start: j < (P + t - (W - 1)) - s0 = t - a, with
    // a = (W - 1) - P + s0 = min(L_ROWS, max(0, W - 1 - P)) (a >= L_ROWS masks
    // nothing). Global layers: s0 0, nothing masked.
    const int W = SLIDING_WINDOW;
    int s0 = 0, a = L_ROWS;
    if (is_sliding) {
        s0 = std::max(0, P - (W - 1));
        a = std::min(L_ROWS, std::max(0, W - 1 - P));
        if (!front_mask) a = L_ROWS;
    }
    const uint32_t l_max = (uint32_t)(P - s0 + L_ROWS);
    assert(l_max < (1u << 24));
    if (s0_out) *s0_out = s0;
    return l_max | ((uint32_t)a << 24);
}

ert_cmd_state verify_layer::run(const bf16* x, bf16* out, unsigned timeout_ms) {
    memcpy(x_buffer.data(), x, (size_t)L_ROWS * D * sizeof(bf16));
    x_buffer.sync_to_device();
    // kept as a member: on a timeout the run must outlive this call
    last_run = app.create_run(x_buffer, proj_buffer, rms_buffer, rope_buffer, kv_cache);
    last_run.start();
    ert_cmd_state state;
    try {
        state = last_run.wait(std::chrono::milliseconds(timeout_ms));
    } catch (const std::exception& e) {
        // the run can be left in NEW / RUNNING, and freeing a busy run aborts
        // in XRT, so the caller holds the context and exits
        std::cerr << "[error] run wait threw: " << e.what() << std::endl;
        state = ERT_CMD_STATE_ABORT;
    }
    if (state != ERT_CMD_STATE_COMPLETED) {
        // never free a run the device may still own: move it to the heap and leak it
        (void)new xrt::run(std::move(last_run));
        return state;
    }
    x_buffer.sync_from_device();
    memcpy(out, x_buffer.data() + (size_t)L_ROWS * D, (size_t)L_ROWS * D * sizeof(bf16));
    kv_cache.sync_from_device();
    return state;
}

float verify_layer::bench(int calls, int ctx, unsigned timeout_ms) {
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

void verify_layer::fill_kv(const bf16* k_rows, const bf16* v_rows, int n) {
    assert(n <= MAX_L);
    kv_cache.memset((bf16)0.0f);
    for (int j = 0; j < n; j++) {
        for (int col = 0; col < attn_cols; col++) {
            const size_t src = (size_t)j * DK + col * kv_col_row;
            memcpy(kv_cache.data() + kv_block(col, 0) * kv_col_half + (size_t)j * kv_col_row, k_rows + src, kv_col_row * sizeof(bf16));
            memcpy(kv_cache.data() + kv_block(col, 1) * kv_col_half + (size_t)j * kv_col_row, v_rows + src, kv_col_row * sizeof(bf16));
        }
    }
    kv_cache.sync_to_device();
}

void verify_layer::poison_kv(int r0, int r1, const bf16* k_row) {
    for (int j = r0; j < r1; j++) {
        for (int col = 0; col < attn_cols; col++) {
            memcpy(kv_cache.data() + kv_block(col, 0) * kv_col_half + (size_t)j * kv_col_row, k_row + col * kv_col_row, kv_col_row * sizeof(bf16));
            bf16* v = kv_cache.data() + kv_block(col, 1) * kv_col_half + (size_t)j * kv_col_row;
            for (size_t e = 0; e < kv_col_row; e++) v[e] = bf16(64.0f);
        }
    }
    kv_cache.sync_to_device();
}

void verify_layer::get_kv_row(int idx, bf16* k, bf16* v) {
    for (int col = 0; col < attn_cols; col++) {
        memcpy(k + col * kv_col_row, kv_cache.data() + kv_block(col, 0) * kv_col_half + (size_t)idx * kv_col_row, kv_col_row * sizeof(bf16));
        memcpy(v + col * kv_col_row, kv_cache.data() + kv_block(col, 1) * kv_col_half + (size_t)idx * kv_col_row, kv_col_row * sizeof(bf16));
    }
}

/// The whole pass. The order matters in two places:
///  - the replay is posted only after the append has landed (same shims, so
///    npu_dma_wait orders them), and only after phase 1's weights: the CUs need
///    the new q / k / v before they can take any context;
///  - o's weights go after the replay: o needs the attention output, and a
///    weight round the array cannot consume yet would block the host before it
///    posts the replay the array is waiting for.
void verify_layer::_gen_sequence(npu_sequence* seq, int P) {
    int s0 = 0;
    const uint32_t word = attn_word(P, sliding, front_mask_on, &s0);
    const int l_max = (int)(word & 0xFFFFFF);
    seq->clear_cmds();

    // the packed attention word, one per score / value core
    for (int i = 0; i < attn_cus; i++) {
        seq->rtp_write(get_tile(attn_qk_rc[i][0], attn_qk_rc[i][1]), l_qk_address[i], word);
        seq->rtp_write(get_tile(attn_kv_rc[i][0], attn_kv_rc[i][1]), l_kv_address[i], word);
    }

    // x, all rows in one transfer (packet 0: the rms tile splits it back into rows)
    seq->npu_dma_memcpy_nd(sizeof(bf16), x_arg_idx, MM2S, xyr_tile, bd_0, it_channel_0,
        {0, 0, 0, 0}, {1, 1, 1, (uint32_t)(L_ROWS * D)}, {0, 0, 0, 1}, 0, 0, false, aggressive_cache);
    // the 4 norm weights, one D per norm as the rms tile asks for them (packet 0,
    // told apart from x by the tile-side channel)
    seq->npu_dma_memcpy_nd(sizeof(bf16), w_rms_arg_idx, MM2S, xyr_tile, bd_1, it_channel_1,
        {0, 0, 0, 0}, {1, 1, 1, (uint32_t)(4 * D)}, {0, 0, 0, 1}, 0, 0, false, aggressive_cache);
    // cos | sin per row, q_norm, k_norm; no_cache: rewritten whenever P changes
    seq->npu_dma_memcpy_nd(sizeof(bf16), w_rope_arg_idx, MM2S, rope_tile, bd_3, it_channel_0,
        {0, 0, 0, 0}, {1, 1, 1, (uint32_t)(L_ROWS * ROPE_DIM + 2 * DH)}, {0, 0, 0, 1}, -1, 0, false, no_cache);

    _append_kv(seq, P);

    // h2, the layer output, behind the input rows. D does not fit one 10-bit
    // dimension once bf16 sizes are halved, so a row is 4 x D/4.
    static_assert(D % 4 == 0 && D / 4 <= 2048, "h2 row split");
    seq->npu_dma_memcpy_nd(sizeof(bf16), x_arg_idx, S2MM, xyr_tile, bd_6, it_channel_1,
        {0, 0, 0, (uint32_t)(L_ROWS * D)}, {1, (uint32_t)L_ROWS, 4, (uint32_t)(D / 4)},
        {0, (uint32_t)D, (uint32_t)(D / 4), 1}, -1, 0, true);

    // phase 1: K dup | V dup | Q (10 rounds, to the RoPE tile) then the output
    // gate (8 rounds, parked in MT[3]); one contiguous region of the blob
    _move_weights_q4k(seq, PHASE1_ROWS, D, OFF_PHASE1);

    // the append, waited on per column and per plane
    for (int c = 0; c < attn_cols; c++) {
        seq->npu_dma_wait(attn_shims[c], S2MM, it_channel_0);   // K
        seq->npu_dma_wait(attn_shims[c], S2MM, it_channel_1);   // V
    }
    _replay_kv(seq, s0, l_max);

    _move_weights_q4k(seq, D, DQ, OFF_O);
    _move_weights_q4k(seq, 2 * (size_t)INTERMEDIATE, D, OFF_UP_GATE);
    _move_weights_q4k(seq, D, INTERMEDIATE, OFF_DOWN);

    seq->npu_dma_wait(xyr_tile, S2MM, it_channel_1);
    seq->cmds2seq();
}

/// The RoPE tile sends each new row's K and V per column and per plane, with
/// its own packet id each, so column c's shim takes K on S2MM ch0 and V on ch1:
/// rows P .. P + L_ROWS - 1 of that column's K / V block, one BD each.
void verify_layer::_append_kv(npu_sequence* seq, int P) {
    assert((size_t)(P + L_ROWS) <= kv_rows);
    const npu_bd_id append_bd[2] = {bd_3, bd_4};
    for (int c = 0; c < attn_cols; c++) {
        for (int kv = 0; kv < 2; kv++) {
            const size_t off = kv_block(c, kv) * kv_col_half + (size_t)P * kv_col_row;
            seq->npu_dma_memcpy_nd(sizeof(bf16), kv_cache_arg_idx, S2MM, attn_shims[c], append_bd[kv],
                kv == 0 ? it_channel_0 : it_channel_1,
                {0, 0, 0, (uint32_t)off}, {1, 1, (uint32_t)L_ROWS, (uint32_t)kv_col_row},
                {0, 0, (uint32_t)kv_col_row, 1}, -1, 0, true);
        }
    }
}

/// The context out of the cache into the two attention columns, in chunks of
/// 16 rows starting at s0: ceil(l_max / 16) chunks, the count both attention
/// kernels walk (they mask the keys past each row's own count). The CUs score
/// ATTN_G rows per pass over the context, so the whole walk is repeated
/// L_ROWS / ATTN_G times -- in the queue's repeat count (size[0], 6 bits), the
/// only axis that replays a BD from the same address.
void verify_layer::_replay_kv(npu_sequence* seq, int s0, int l_max) {
    static_assert(L_ROWS % ATTN_G == 0, "ATTN_G must divide L_ROWS");
    const uint32_t replays = (uint32_t)(L_ROWS / ATTN_G);
    const uint32_t chunks = (uint32_t)((l_max + L_CHUNK - 1) / L_CHUNK);
    assert(replays < 64);
    assert(chunks <= 1023);   // dim1 is 10 bits
    assert((size_t)s0 + chunks * L_CHUNK <= kv_rows);
    const npu_bd_id replay_bd[2] = {bd_0, bd_1};
    for (int c = 0; c < attn_cols; c++) {
        for (int kv = 0; kv < 2; kv++) {
            const size_t off = kv_block(c, kv) * kv_col_half + (size_t)s0 * kv_col_row;
            // no_cache: rows the append wrote earlier in this same run
            seq->npu_dma_memcpy_nd(sizeof(bf16), kv_cache_arg_idx, MM2S, attn_shims[c], replay_bd[kv],
                kv == 0 ? it_channel_0 : it_channel_1,
                {0, 0, 0, (uint32_t)off}, {replays, chunks, (uint32_t)L_CHUNK, (uint32_t)kv_col_row},
                {0, (uint32_t)(L_CHUNK * kv_col_row), (uint32_t)kv_col_row, 1}, -1, 0, false, no_cache);
        }
    }
}

/// One round = 16 proj cores x 32 rows. Per round and proj shim (cols 0, 1, 6, 7)
/// channel 0 streams row blocks round * 16 + col * 4 + {0, 1}, channel 1 + {2, 3}
/// (the reordered pair = one contiguous range of 2 * blocks_per_row blocks).
/// The BD ids alternate between two sets so round r + 1 can be posted while
/// round r is still streaming. w_offset is in bytes.
void verify_layer::_move_weights_q4k(npu_sequence* seq, size_t Dout, size_t Din, size_t w_offset) {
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

void verify_layer::_wait_proj_weights(npu_sequence* seq) {
    for (uint32_t col = 0; col < 4; col++) {
        seq->npu_dma_wait(mvm_tiles[col], MM2S, it_channel_0);
        seq->npu_dma_wait(mvm_tiles[col], MM2S, it_channel_1);
    }
}
