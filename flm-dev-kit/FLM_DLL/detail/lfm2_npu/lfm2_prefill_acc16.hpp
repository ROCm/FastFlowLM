// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file lfm2_prefill_acc16.hpp
/// \brief LFM2 prefill with its matmuls on mm_acc16s.xclbin: the Q4 weights go in as they are
///        (no dequant step), the attention stays on attn.xclbin, the short convolution runs on
///        the CPU. One layer at a time, at most MAX_ROWS rows at a time.
#pragma once
#include <map>
#include <memory>
#include <vector>
#include "models/lfm2/lfm2_npu.hpp"
#include "modules/mha.hpp"
#include "lfm2_model_def.hpp"
#include "lfm2_embedding.hpp"

namespace lfm2_acc16 {

/// true if the model's kernel folder has mm_acc16s.xclbin and FLM_LFM2_ACC16 is not 0
bool available(const LM_Config& config);

class prefill_context {
public:
    prefill_context(npu_xclbin_manager* npu, lfm2_desc* desc, const LM_Config& config, uint32_t MAX_L);

    void set_max_length(uint32_t MAX_L);
    void set_kv_layout(size_t K03, size_t K47, size_t V03, size_t V47);

    /// \return false if a weight does not fit the Q4_K blocks (a Q4_1 with mins)
    bool load_layer_weights(int layer, Q4NX& q4nx);

    /// \brief Runs `ids` through all layers; the last row of the last layer lands in `x_last`.
    void prefill(const std::vector<int>& ids, int L_begin, const lfm2_embedding& embedding,
                 std::vector<buffer<bf16>>& rms_weights, std::vector<buffer<bf16>>& rope_rms_weights,
                 std::vector<buffer<bf16>>& kv_caches, buffer<bf16>& x_last);

private:
    static constexpr int MAX_ROWS = 2048;
    static constexpr int MHA_ROWS = 256;    // the mha kernel runs whole multiples of this

    /// the rows of one pass over the layers
    struct piece {
        int pos0;       ///< context position of the first new token
        int L;          ///< new tokens
        int off;        ///< their first row in a matmul (pos0 % 512)
        int R;          ///< rows of a matmul
        int mha_off;    ///< their first row in the attention (pos0 % mha chunk)
    };

    /// the matmuls of a layer, generated once per row count
    struct mm_apps {
        npu_app qkv, conv_in, out, upgate, down;
    };

    enum part { EMBED, NORM, QKV, ROPE_KV, ATTN, CONV_IN, CONV, OUT_PROJ, UPGATE, DOWN, SYNC, PARTS };

    piece _cut(int pos0, int remaining) const;
    mm_apps& _apps(uint32_t R);
    void _attention(int layer, const piece& p, mm_apps& mm, buffer<bf16>& rope_rms, buffer<bf16>& kv_cache);
    void _convolution(int layer, const piece& p, mm_apps& mm, buffer<bf16>& kernel, buffer<bf16>& conv_cache);
    /// residual += y (if `add`), then x = rms_norm(residual) * w (if `w`)
    void _add_norm(const piece& p, bool add, const bf16* w);
    void _sync_x(const piece& p);
    void _sync_y(const piece& p, uint32_t Dout);
    void _tick(part what);

    lfm2_desc* desc;
    npu_app_manager* mm_mgr;
    npu_app_manager* mha_mgr;
    npu_app mha_engine;
    std::unique_ptr<MHA> mha_seq_gen;
    uint32_t MAX_L;
    int mha_begin = -1, mha_end = -1;       // range of the current mha sequence
    size_t K03 = 0, K47 = 0, V03 = 0, V47 = 0;

    // byte offsets of the matrices in a layer's weight buffer
    size_t upgate_offset, down_offset, slot0_offset;
    std::vector<buffer<u8>> weights;

    std::map<uint32_t, std::unique_ptr<mm_apps>> by_rows;
    buffer<u8> x;               ///< device: bfp16 input of the next matmul
    buffer<u8> hid;             ///< device: the gated mlp hidden state, bfp16
    buffer<bf16> y;             ///< device: matmul output
    buffer<bf16> q;             ///< device: attention queries
    buffer<bf16> mixer_out;     ///< device: attention output
    std::vector<bf16> residual; ///< host: the residual stream
    std::vector<bf16> bx;       ///< host: conv input, two history rows then the piece

    double spent_us[PARTS] = {};
    time_utils::time_point last_tick;
};

}  // namespace lfm2_acc16
