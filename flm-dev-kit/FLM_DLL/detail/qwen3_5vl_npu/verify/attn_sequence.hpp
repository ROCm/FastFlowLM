// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file verify/attn_sequence.hpp
/// \brief qwen3.5-dflash2 verify: the gated full-attention layer over L_TOKENS rows.
///
/// Port of `decoding_layer::_gen_sequence()` from
/// FLM_Xclbin/Qwen3_8/gated_attention_verify/host (built with
/// MODEL_TYPE=QWEN3_5_4B L_TOKENS=8 ATTN_G=1, the app attn, or ATTN_G=2, the
/// app attn2, see FLM_Xclbin/Qwen3_5/verify_switches/build.sh), argument for
/// argument. The structure follows
/// detail/qwen3_8mtp_npu/verify/npu/attn_sequence.hpp; here the context is
/// replayed L/ATTN_G times.
///
/// The layer runs on the decode engine's own buffers:
///   - q|k|v and the output gate from the base weight BO (the base writes
///     q, k, v, gate back to back with the same reorder), then o, up|gate,
///     down, all at the base descriptor offsets;
///   - both norms from the base rms BO;
///   - the k|v append and the replay on the base KV BO: two planes,
///     [MAX_L][DK] then [MAX_L][DV], the same as the decode layer's, so a
///     verify pass leaves the cache exactly as L decode steps would have
///     (rows past the accepted ones are simply overwritten later);
///   - a rope BO of its own: L cos|sin rows, then q_norm and k_norm.
///
/// The context length is baked into the RTP key count, the append address and
/// the replay length, so the sequence is rebuilt for every pass.
///
/// Ordering rules (all deadlock rather than answer wrongly):
///   1. the five `_move_weights()` rounds are positional: q|k|v, z, o,
///      up|gate, down;
///   2. every read is posted before any weights move;
///   3. the append is waited on per column and per plane before the replay,
///      on the same two shims;
///   4. o after the replay, up|gate after o, down after up|gate.
#pragma once

#include "npu_utils/npu_instr_utils.hpp"
#include "typedef.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdlib>

struct qwen3_5vl_desc;

namespace q35v {

/// The verify attention's ATTN_G: 1, the app attn (verify_switches/build.sh VERIFY_ATTN_G; the host must be
/// told when attn is built with another), or QWEN35_VERIFY_ATTN_G=2, the app attn2. attn2 runs half the KV
/// replays (~1.3 ms per cycle at 1k) but its output varied run to run on some Windows machines.
inline int verify_attn_g() {
    const char* e = std::getenv("QWEN35_VERIFY_ATTN_G");
    int g = e ? std::atoi(e) : 0;
    return (g == 1 || g == 2 || g == 4 || g == 8) ? g : 1;
}
/// QWEN35_VERIFY_ATTN_G=2 runs the app attn2 (built with ATTN_G=2) in place of attn
inline bool verify_attn2() { static const bool v = std::getenv("QWEN35_VERIFY_ATTN_G") && verify_attn_g() == 2; return v; }

/// The attention verify design's floorplan (decoding_layer.hpp). Not the
/// delta-net design's: this xyr_tile is IT2.
namespace attn_tiles {
constexpr npu_tiles xyr_tile          = IT2;   ///< x, norms in; h2 out on S2MM ch1
constexpr npu_tiles attn_tile         = IT3;   ///< the rope block in
constexpr npu_tiles attn_col_tiles[2] = {IT4, IT5};
/// A CU is a qk core with its kv core directly north; swapped, it gives zeros.
constexpr npu_tiles attn_qk_tiles[4]  = {CT04, CT24, CT05, CT25};
constexpr npu_tiles attn_kv_tiles[4]  = {CT14, CT34, CT15, CT35};
constexpr npu_tiles mvm_tiles[4]      = {IT0, IT1, IT6, IT7};

constexpr int x_arg_id    = 0;   ///< the shared activation BO
constexpr int proj_arg_id = 1;   ///< the base layer's Q4_K weights
constexpr int rms_arg_id  = 2;   ///< the base layer's rms BO
constexpr int rope_arg_id = 3;   ///< | cos|sin per token | q_norm | k_norm |
constexpr int kv_arg_id   = 4;   ///< the base KV BO, | k plane | v plane |
} // namespace attn_tiles

/// Where each attention core keeps its key count. Per build: verify_switches'
/// build.sh fails when the attn app's RTPs are anywhere else.
struct attn_rtp {
    uint32_t qk = 57344;   ///< RTP_L_attn_qk_core_{2,4}_{4,5}
    uint32_t kv = 36864;   ///< RTP_L_attn_kv_core_{3,5}_{4,5}
};

/// One attention verify layer's geometry and offsets, in bf16 words.
struct attn_layout {
    static constexpr int L_CHUNK = 16;     ///< keys per replayed chunk
    static constexpr int CHUNKS_LIMIT = 1024;  ///< the replay's 10-bit chunk count

    int L = 0;                  ///< rows per pass, the xclbin's L_TOKENS
    int ATTN_G = 0;             ///< rows scored per replayed chunk
    int D = 0, I = 0;
    int DH = 0, DQ = 0, DK = 0, DV = 0;
    int qkv_out = 0;            ///< DQ + DK + DV
    int kv_heads_per_column = 0;
    int rope_dim = 0;
    int MAX_L = 0;              ///< the base KV BO's plane rows

    size_t w_qkv = 0, w_z = 0, w_o = 0, w_upgate = 0, w_down = 0;
    size_t rms_offset = 0;
    size_t rope_words = 0;      ///< L * rope_dim + 2 * DH
    size_t kv_words = 0;        ///< MAX_L * (DK + DV)

    size_t k_at(int t) const { return (size_t)t * (size_t)DK; }
    size_t v_at(int t) const { return (size_t)MAX_L * (size_t)DK + (size_t)t * (size_t)DV; }

    /// whether a pass at context `ctx` fits: the append, and the replay
    /// rounded up to whole chunks, stay inside the planes
    bool fits(int ctx) const;

    /// \param desc   the base model description
    /// \param L      rows per pass (L_TOKENS)
    /// \param MAX_L  the base KV cache's plane rows
    /// \param attn_g the xclbin's ATTN_G
    static attn_layout build(qwen3_5vl_desc& desc, int L, int MAX_L, int attn_g);
};

/// Emit the whole pass at context `ctx` into `seq`. x_in and x_out are word
/// offsets into the activation BO. Throws if the pass does not fit.
void gen_attn_seq(npu_sequence* seq, const attn_layout& t, int ctx,
                  size_t x_in, size_t x_out, const attn_rtp& rtp);

} // namespace q35v
