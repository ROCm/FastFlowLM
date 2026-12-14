// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file verify/gdn_sequence.hpp
/// \brief qwen3.5-dflash2 verify: the gated-delta-net layer over L_TOKENS rows.
///
/// Port of `linear_decoding_layer::_gen_linear_sequence()` from
/// FLM_Xclbin/Qwen3_8/gate_delta_net_verify/host (built with
/// MODEL_TYPE=QWEN3_5_4B), argument for argument: a changed number here changes
/// hardware behaviour, not an API. The structure follows
/// detail/qwen3_8mtp_npu/verify/npu/delta_sequence.hpp; nothing is shared with
/// it (no inline headers across detail/ directories).
///
/// What differs from the dev-kit host is only where the data lives, so the
/// verify layers run on the decode engine's own buffers:
///   - the projections are read from the base layer's weight BO at the base
///     descriptor offsets (the same Q4_K reorder, up|gate woven 512 rows);
///   - both norms from the base rms BO (pre then post, adjacent);
///   - conv taps | ssm_norm | a/b bias block | alpha | beta from an aux BO of
///     the verify path's own (the base aux BO has no full bias block), so the
///     a/b stream reads the aux argument, not the weight argument. The same BO
///     carries the pass's outputs behind the weights, each 64-byte aligned:
///     the conv windows out and the triplet arena. The host replays S from the
///     arena after the pass, so each layer keeps its own;
///   - the conv window in and S in are the layer's linear cache BO, the decode
///     state as is (no verify tail, so its size and save/restore stay the base's);
///   - x in and h2 out are word offsets into one shared activation BO, so the
///     32 layers chain without copies.
///
/// Ordering rules (all deadlock rather than answer wrongly):
///   1. the five `_move_weights()` rounds are positional against proj_main():
///      qkv, z, o, up|gate, down;
///   2. every read is posted before any weights move;
///   3. the a/b weights go before qkv and once per token, the bias block first
///      every time (no prologue BD);
///   4. o after the arena read-back, up|gate after o, down after up|gate.
#pragma once

#include "npu_utils/npu_instr_utils.hpp"
#include "typedef.hpp"

#include <cstddef>
#include <cstdint>

struct qwen3_5vl_desc;

namespace q35v {

/// The delta-net verify design's floorplan (linear_decoding_layer.hpp).
namespace gdn_tiles {
constexpr npu_tiles xyr_tile      = IT3;   ///< x in, norms in, h2 out
constexpr npu_tiles state_tile    = IT4;   ///< S in (ch0), arena read-back (ch1)
constexpr npu_tiles conv_tile     = IT5;   ///< a/b (ch0) and conv (ch1) in; conv out, a/b scatter
constexpr npu_tiles arena_in_tile = IT6;   ///< k|v|q triplets into the arena
constexpr npu_tiles mvm_tiles[4]  = {IT0, IT1, IT6, IT7};

constexpr int x_arg_id   = 0;   ///< the shared activation BO
constexpr int proj_arg_id = 1;  ///< the base layer's Q4_K weights
constexpr int rms_arg_id = 2;   ///< the base layer's rms BO
constexpr int aux_arg_id = 3;   ///< | conv taps | ssm_norm | a/b bias | alpha | beta | conv out | arena |
constexpr int kv_arg_id  = 4;   ///< | conv in | S |, the base linear cache
} // namespace gdn_tiles

/// One delta-net verify layer's geometry and offsets, in bf16 words.
struct gdn_layout {
    int L = 0;                          ///< rows per pass, the xclbin's L_TOKENS
    int D = 0, I = 0;
    int qkv_out = 0;                    ///< conv channels, Linear_DQKV
    int z_out = 0;                      ///< Linear_DV
    int v_heads = 0, v_heads_padded = 0;
    int head_dim = 0;                   ///< qk and v head dims (equal)
    int conv_k = 0;
    int ab_out = 0;                     ///< 2 * v_heads_padded

    // arena: per (head, token) [ k | alpha f32 | v | beta f32 | q | pad ]
    int triplet_stride = 0;             ///< head_dim + 2
    int arena_block = 0;                ///< 3 * triplet_stride
    int arena_heads = 0;                ///< v_heads_padded

    // arg 1: the base weight BO
    size_t w_qkv = 0, w_z = 0, w_o = 0, w_upgate = 0, w_down = 0;
    // arg 2: the base rms BO
    size_t rms_offset = 0;
    size_t rms_words = 0;               ///< 2 * D
    // arg 3: the verify aux BO
    size_t conv_w_words = 0;            ///< conv_k * qkv_out
    size_t aux_w_words = 0;             ///< conv taps + ssm_norm, one stream
    size_t ab_bias_offset = 0;          ///< the bias block, then alpha, then beta
    size_t ab_block_words = 0;          ///< one q8_0 32x256 block
    size_t ab_alpha_offset = 0;
    size_t ab_beta_offset = 0;
    size_t conv_out_offset = 0;         ///< 64-byte aligned
    size_t conv_out_words = 0;          ///< (L + conv_k - 2) * qkv_out
    size_t arena_offset = 0;            ///< 64-byte aligned
    size_t arena_words = 0;
    size_t aux_words = 0;
    // arg 4: the linear cache BO
    size_t conv_words = 0;              ///< (conv_k - 1) * qkv_out pre-conv rows
    size_t s_offset = 0;
    size_t s_words = 0;                 ///< f32 state in bf16 words
    size_t state_words = 0;             ///< the decode state, conv in + S
    size_t kv_words = 0;                ///< == state_words

    /// accept length j (1 .. L): its conv window, in words from conv_out_offset
    size_t conv_out_at(int accept_len) const { return (size_t)(accept_len - 1) * (size_t)qkv_out; }
    /// (head, token)'s arena block, in words from arena_offset
    size_t arena_at(int head, int tok) const {
        return ((size_t)head * (size_t)L + (size_t)tok) * (size_t)arena_block;
    }

    /// \param desc the base model description (offsets from its linear layer descriptors)
    /// \param L    rows per pass; must match the xclbin's L_TOKENS
    static gdn_layout build(qwen3_5vl_desc& desc, int L);
};

/// Emit the whole pass into `seq`. x_in and x_out are word offsets into the
/// activation BO: x_in holds L rows of D, h2 lands at x_out. Independent of
/// the context length, so one sequence per (x_in, x_out) pair is built once.
void gen_gdn_seq(npu_sequence* seq, const gdn_layout& t, size_t x_in, size_t x_out);

} // namespace q35v
