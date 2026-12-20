// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#ifndef __VERIFY_LAYER_HPP__
#define __VERIFY_LAYER_HPP__

#include "models.h"
#include "npu_utils/npu_utils.hpp"
#include "utils/utils.hpp"
#include "buffer.hpp"

#include <chrono>

#ifndef ATTN_G
#define ATTN_G 1
#endif

/// One Muse-Glimmer-1.5-30B decoder layer for L_ROWS consecutive token rows
/// (the DFlash-2 verify pass) on the verify layer.xclbin.
///
/// Run arguments, the same order and the same weight blobs as the 1-row decode
/// layer (../dense_decoding):
///   0 x      2 * L_ROWS * D bf16: rows in at 0, the layer output (h2) at L_ROWS * D
///   1 proj   Q4_K weights, models.h (phase 1 [K dup | V dup | Q | gate], o, up|gate, down)
///   2 rms    the 4 norm weights, 4 * D bf16 [input | post_attn | pre_ffn | post_ffn]
///   3 rope   L_ROWS * 128 bf16 (cos 64 | sin 64 per row) + q_norm 128 + k_norm 128
///   4 kv     the KV cache, the decode layout (below)
///
/// KV cache: 4 blocks of KV_ROWS x 256 bf16, [K col 0][K col 1][V col 0][V col 1];
/// column 0 holds dup heads 0, 1 (original kv head 0), column 1 dup heads 2, 3
/// (original head 1). Row r is token r. KV_ROWS = MAX_L + 16, since the replay
/// reads whole 16-row chunks. This is the decode layer's layout, so decode and
/// verify can share one cache.
///
/// One call with P rows already cached appends rows P .. P + L_ROWS - 1 and
/// attends row t to rows [first(t), P + t] (causal, sliding window on SWA layers).
class verify_layer {
public:
    verify_layer(npu_app_manager* app_mgr, const std::string& xclbin_path, int max_l);

    /// proj.bin / rms.bin / qk_norm.bin from work/pack_layer.py
    void load_raw(const std::string& weight_dir);
    /// sliding: RoPE + 2048 window (l % 4 != 3); global: NoPE (cos 1, sin 0), no window
    void set_layer_kind(bool sliding);
    /// test only: on a sliding layer, drop the front mask inside chunk 0 (negative control)
    void set_front_mask(bool on) { front_mask_on = on; }

    /// P = rows already in the cache; the next call writes rows P .. P + L_ROWS - 1
    void set_context_length(int P);
    int context_length() const { return P_cached; }

    /// One verify pass over L_ROWS rows. x and out are L_ROWS x D. Bounded: on
    /// anything but COMPLETED returns that state (the run is leaked, never
    /// freed) and the caller must not run again.
    ert_cmd_state run(const bf16* x, bf16* out, unsigned timeout_ms);

    /// NPU time per call in ms over `calls` back-to-back calls (one runlist, no
    /// syncs) with P = ctx cached rows. Returns < 0 on a timeout.
    float bench(int calls, int ctx, unsigned timeout_ms);

    /// KV rows 0..n-1 from k / v ([n, 512] bf16, dup heads [h0|h0|h1|h1]);
    /// every other row is zeroed, so a missing append reads back as zeros.
    void fill_kv(const bf16* k_rows, const bf16* v_rows, int n);
    /// overwrite rows [r0, r1) with a recent K row and V = 64: any read of them wrecks the output
    void poison_kv(int r0, int r1, const bf16* k_row);
    void get_kv_row(int idx, bf16* k, bf16* v);

    static constexpr int kv_block(int col, int kv) { return 2 * kv + col; }

    /// The attention RTP word for P cached rows (kernels/attn_qk.cc):
    /// bits 0..23 l_max = (P - s0) + L_ROWS, the streamed keys of the last row;
    /// bits 24..31 a, the front allowance: row t masks streamed keys j < max(0, t - a).
    /// s0 = the first cache row streamed.
    static uint32_t attn_word(int P, bool sliding, bool front_mask, int* s0_out);

private:
    npu_app_manager* app_mgr;
    npu_app app;
    int MAX_L;
    size_t kv_rows;        // rows per KV block (MAX_L + 16)
    size_t kv_col_row = 2 * muse_glimmer::DH;   // 256: 2 dup heads per column
    size_t kv_col_half;    // elements of one block
    bool sliding = true;
    bool front_mask_on = true;
    int P_cached = 0;

    buffer<bf16> x_buffer;
    buffer<u8> proj_buffer;
    buffer<bf16> rms_buffer;
    buffer<bf16> rope_buffer;
    buffer<bf16> kv_cache;
    buffer<float> inv_freq;
    xrt::run last_run;
    xrt::runlist last_runlist;

    int x_arg_idx = 0;
    int w_proj_arg_idx = 1;
    int w_rms_arg_idx = 2;
    int w_rope_arg_idx = 3;
    int kv_cache_arg_idx = 4;

    static constexpr npu_tiles xyr_tile = IT2;     // x in, norm weights in, h2 out
    static constexpr npu_tiles rope_tile = IT3;    // cos/sin + qk-norm weights in
    static constexpr npu_tiles mvm_tiles[4] = {IT0, IT1, IT6, IT7};
    static constexpr int attn_cus = 4;
    static constexpr int attn_cols = 2;
    /// {row, col} of the score (qk) and value (kv) cores, the RTP owners
    static constexpr int attn_qk_rc[attn_cus][2] = {{2, 4}, {4, 4}, {2, 5}, {4, 5}};
    static constexpr int attn_kv_rc[attn_cus][2] = {{3, 4}, {5, 4}, {3, 5}, {5, 5}};
    /// each attention column's shim: K / V append in (S2MM ch0 / ch1), replay out (MM2S ch0 / ch1)
    static constexpr npu_tiles attn_shims[attn_cols] = {IT4, IT5};
    static constexpr int L_CHUNK = 16;
    uint32_t l_qk_address[attn_cus];
    uint32_t l_kv_address[attn_cus];

    void _read_rtp_addresses(const std::string& xclbin_path);
    void _set_rope(int P);
    void _gen_sequence(npu_sequence* seq, int P);
    void _append_kv(npu_sequence* seq, int P);
    void _replay_kv(npu_sequence* seq, int s0, int l_max);
    void _move_weights_q4k(npu_sequence* seq, size_t Dout, size_t Din, size_t w_offset);
    void _wait_proj_weights(npu_sequence* seq);
};

#endif
