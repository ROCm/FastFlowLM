// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#ifndef __DECODING_LAYER_HPP__
#define __DECODING_LAYER_HPP__

#include "models.h"
#include "npu_utils/npu_utils.hpp"
#include "utils/utils.hpp"
#include "buffer.hpp"

#include <chrono>

/// One Muse-Glimmer-1.5-30B decoder layer, one token per call, on the
/// MUSE_GLIMMER_30B layer.xclbin.
///
/// Run arguments: 0 x (D bf16, in and out), 1 proj weights (Q4_K, see
/// models.h), 2 the 4 norm weights (4 * D bf16), 3 RoPE + qk-norm (384 bf16:
/// cos 64 | sin 64 | q_norm 128 | k_norm 128), 4 the KV cache.
///
/// KV cache: 4 blocks of KV_ROWS x 256 bf16, [K col 0][K col 1][V col 0][V col 1];
/// column 0 holds dup heads 0, 1 (both original kv head 0), column 1 dup heads
/// 2, 3 (original head 1). Row r is token r (absolute position). KV_ROWS =
/// MAX_L + 16: attention reads whole 16-row chunks starting at first_row, so
/// up to 15 rows past the last token.
class decoding_layer {
public:
    decoding_layer(npu_app_manager* app_mgr, const std::string& xclbin_path, int max_l);

    /// proj.bin / rms.bin / qk_norm.bin from work/pack_layer.py
    void load_raw(const std::string& weight_dir);
    /// RoPE on (sliding layers) or off (global layers: cos 1, sin 0); window on sliding layers
    void set_layer_kind(bool sliding);
    /// test only: off = a sliding layer attends to every cached row (RoPE stays on)
    void set_window(bool on) { window_on = on; }

    /// tokens already in the cache; the next call writes row L and attends to [first_row, L]
    void set_context_length(int L);
    int context_length() const { return current_context_length; }

    /// One token. Bounded: on anything but COMPLETED returns that state; the
    /// caller must not run again (see host.cpp). Output in out (D).
    ert_cmd_state step(const bf16* x, bf16* out, unsigned timeout_ms);

    /// NPU time per call in ms over `calls` back-to-back calls (one runlist, no
    /// syncs) at context length ctx. Returns < 0 on a timeout.
    float bench(int calls, int ctx, unsigned timeout_ms);

    /// KV rows 0..n-1 from k / v ([n, 512] bf16, dup heads [h0|h0|h1|h1])
    void fill_kv(const bf16* k_rows, const bf16* v_rows, int n);
    void get_kv_row(int idx, bf16* k, bf16* v);

    static constexpr int kv_block(int col, int kv) { return 2 * kv + col; }

private:
    npu_app_manager* app_mgr;
    npu_app app;
    int MAX_L;
    size_t kv_rows;        // rows per KV block (MAX_L + 16)
    size_t kv_col_row = 2 * muse_glimmer::DH;   // 256: 2 dup heads per column
    size_t kv_col_half;    // elements of one block
    bool sliding = true;
    bool window_on = true;
    int current_context_length = 0;

    buffer<bf16> x_buffer;
    buffer<u8> proj_buffer;
    buffer<bf16> rms_buffer;
    buffer<bf16> rope_buffer;
    buffer<bf16> kv_cache;
    buffer<float> inv_freq;
    xrt::run last_run;
    xrt::runlist last_runlist;

    int xy_arg_idx = 0;
    int w_proj_arg_idx = 1;
    int w_rms_arg_idx = 2;
    int w_rope_arg_idx = 3;
    int kv_cache_arg_idx = 4;

    static constexpr npu_tiles xyr_tile = IT2;
    static constexpr npu_tiles mvm_tiles[4] = {IT0, IT1, IT6, IT7};
    static constexpr int attn_cus = 4;
    static constexpr int attn_cols = 2;
    static constexpr int attn_qk_rc[attn_cus][2] = {{2, 3}, {4, 3}, {2, 4}, {4, 4}};
    static constexpr int attn_kv_rc[attn_cus][2] = {{3, 3}, {5, 3}, {3, 4}, {5, 4}};
    static constexpr npu_tiles attn_shims[attn_cols] = {IT3, IT4};
    static constexpr npu_tiles kv_write_shim[2] = {IT3, IT4};
    static constexpr int L_CHUNK = 16;
    uint32_t l_qk_address[attn_cus];
    uint32_t l_kv_address[attn_cus];

    void _read_rtp_addresses(const std::string& xclbin_path);
    void _set_rope(int pos);
    void _gen_sequence(npu_sequence* seq, int L);
    void _receive_kv_cache(npu_sequence* seq, int L);
    void _move_kv_cache(npu_sequence* seq, int first_row, int L_attn);
    void _move_weights_q4k(npu_sequence* seq, size_t Dout, size_t Din, size_t w_offset);
    void _wait_proj_weights(npu_sequence* seq);
};

#endif
