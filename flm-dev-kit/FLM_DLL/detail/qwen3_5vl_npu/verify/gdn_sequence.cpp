// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file verify/gdn_sequence.cpp
/// \brief The whole gated-delta-net verify pass, descriptor for descriptor.
///
/// Every helper is `linear_decoding_layer`'s method of the same name; only the
/// argument ids and base offsets differ (see the header).
#include "gdn_sequence.hpp"

#include "../qwen3_5vl_model_def.hpp"
#include "weight_desc.hpp"

#include <cassert>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace q35v {

using namespace gdn_tiles;

namespace {
size_t q4k_words(size_t elems) { return get_quantization_byte_size(elems, flm_q4k) / sizeof(bf16); }
size_t q80_words(size_t elems) { return get_quantization_byte_size(elems, flm_q80) / sizeof(bf16); }
} // namespace

// ==========================================================================
// geometry
// ==========================================================================
gdn_layout gdn_layout::build(qwen3_5vl_desc& desc, int L) {
    auto bad = [](const std::string& m) {
        throw std::runtime_error("q35v::gdn_layout: " + m);
    };
    auto& lin = *static_cast<qwen3_5vl_linear_layer*>(desc.weight_desc[desc.lin_idx].get());

    gdn_layout t;
    t.L              = L;
    t.D              = (int)desc.D;
    t.I              = (int)desc.intermediate_size;
    t.qkv_out        = (int)desc.Linear_DQKV;
    t.z_out          = (int)desc.Linear_DV;
    t.v_heads        = (int)desc.linear_num_v_heads;
    t.v_heads_padded = (int)desc.linear_num_v_heads_padded;
    t.head_dim       = (int)desc.linear_v_head_dim;
    t.conv_k         = (int)desc.conv_kernel_size;
    t.ab_out         = 2 * t.v_heads_padded;

    t.triplet_stride = t.head_dim + 2;
    t.arena_block    = 3 * t.triplet_stride;
    t.arena_heads    = t.v_heads_padded;

    // the base weight BO, byte offsets to words
    t.w_qkv    = lin.linear_attn_qkv.offset / sizeof(bf16);
    t.w_z      = lin.attn_gate.offset / sizeof(bf16);
    t.w_o      = lin.ssm_out.offset / sizeof(bf16);
    t.w_upgate = lin.ffn_up.offset / sizeof(bf16);
    t.w_down   = lin.ffn_down.offset / sizeof(bf16);

    // both norms as one D + D run
    t.rms_offset = lin.input_layer_norm.offset / sizeof(bf16);
    t.rms_words  = 2 * (size_t)t.D;
    if (lin.post_attntion_norm.offset != lin.input_layer_norm.offset + (size_t)t.D * sizeof(bf16))
        bad("the two norms are not adjacent in the rms BO");
    if (t.rms_offset != 0)
        bad("the input norm does not start the rms BO");

    // the verify aux BO
    t.conv_w_words    = (size_t)t.conv_k * (size_t)t.qkv_out;
    t.aux_w_words     = t.conv_w_words + (size_t)t.head_dim;
    t.ab_bias_offset  = t.aux_w_words;
    t.ab_block_words  = q80_words(32 * 256);
    t.ab_alpha_offset = t.ab_bias_offset + t.ab_block_words;
    t.ab_beta_offset  = t.ab_alpha_offset + q80_words((size_t)t.v_heads_padded * t.D);
    // the per-pass outputs behind the weights, each on a 64-byte line
    auto line = [](size_t w) { return (w + 31) / 32 * 32; };
    t.conv_out_offset = line(t.ab_beta_offset + q80_words((size_t)t.v_heads_padded * t.D));
    t.conv_out_words  = (size_t)(L + t.conv_k - 2) * (size_t)t.qkv_out;
    t.arena_offset    = line(t.conv_out_offset + t.conv_out_words);
    t.arena_words     = (size_t)t.arena_heads * (size_t)L * (size_t)t.arena_block;
    t.aux_words       = line(t.arena_offset + t.arena_words);

    // the linear cache BO: the decode state as is
    t.conv_words      = (size_t)(t.conv_k - 1) * (size_t)t.qkv_out;
    t.s_offset        = t.conv_words;
    t.s_words         = (size_t)t.v_heads * (size_t)t.head_dim * (size_t)desc.linear_qk_head_dim * 2;
    t.state_words     = t.s_offset + t.s_words;
    t.kv_words        = t.state_words;

    if (t.s_offset != desc.get_s_offset())
        bad("S is not where the decode layer keeps it");
    if (t.state_words * sizeof(bf16) != desc.get_linear_cache_size())
        bad("the decode state size disagrees with the base");

    // _receive_layer_out()'s iter field is 6 bits.
    if (L < 1 || L >= 64)          bad("L must be 1 .. 63");
    // h2 goes out in whole 512- or 1024-word runs (a BD dim caps at 1024).
    if (t.D % 512 != 0)            bad("D is not a whole number of 512-word runs");
    // Descriptors fold bf16 to u32 and halve offsets: an odd one truncates.
    if (t.arena_offset % 2 || t.conv_out_offset % 2 || t.s_offset % 2 ||
        t.triplet_stride % 2 || t.arena_block % 2 || t.ab_bias_offset % 2)
        bad("an offset or stride is not an even bf16 word");
    // alpha's hole sits head_dim words into the k sub-block.
    if (desc.linear_qk_head_dim != desc.linear_v_head_dim)
        bad("the triplet arena assumes qk_head_dim == v_head_dim");
    // _move_weights() hands 32 output rows to each of 16 cores per round.
    for (int dout : {t.qkv_out, t.z_out, t.D, 2 * t.I})
        if (dout % (32 * 16) != 0)
            bad("a projection's output width is not a whole 512-row round");
    // _move_alpha_beta_weights() walks whole 32x256 q8_0 blocks.
    if (t.ab_out % 32 != 0 || t.D % 256 != 0)
        bad("the a/b matrix is not a whole number of 32x256 blocks");
    // the bias block carries a and dt as f32, one v_heads_padded run each
    if ((size_t)2 * t.v_heads_padded * 2 > t.ab_block_words)
        bad("a and dt do not fit in the bias block");
    return t;
}

namespace {

// ==========================================================================
// arg 0 -- hidden states in, h2 out
// ==========================================================================
/// All L rows as one run; the rms tile splits them back into rows.
void _send_hidden_states(npu_sequence* seq, const gdn_layout& t, size_t x_in) {
    seq->npu_dma_memcpy_nd(
        sizeof(bf16), x_arg_id, MM2S, xyr_tile, bd_0, it_channel_0,
        {0, 0, 0, (uint32_t)x_in},
        {1, 1, 1, (uint32_t)((size_t)t.L * t.D)},
        {0, 0, 0, 1},
        0, 0, false, aggressive_cache
    );
}

/// Both norms, input then post-attention, as one run (the rms tile's weight
/// BD is self-chained, so the second D words replace the first between phases).
void _send_rms_weights(npu_sequence* seq, const gdn_layout& t) {
    seq->npu_dma_memcpy_nd(
        sizeof(bf16), rms_arg_id, MM2S, xyr_tile, bd_1, it_channel_1,
        {0, 0, 0, (uint32_t)t.rms_offset},
        {1, 1, 1, (uint32_t)t.rms_words},
        {0, 0, 0, 1},
        0, 0, false, aggressive_cache
    );
}

/// h2, flat off the rms tile in token order; split into 1024- or 512-word runs
/// because a BD dimension caps at 1024 after the bf16 fold.
void _receive_layer_out(npu_sequence* seq, const gdn_layout& t, size_t x_out) {
    const uint32_t split = (t.D % 1024 == 0) ? 1024u : 512u;
    seq->npu_dma_memcpy_nd(
        sizeof(bf16), x_arg_id, S2MM, xyr_tile, bd_9, it_channel_1,
        {0, 0, 0, (uint32_t)x_out},
        {(uint32_t)t.L, 1, (uint32_t)t.D / split, split},
        {(uint32_t)t.D, 0, split, 1},
        -1, 0, true
    );
}

// ==========================================================================
// arg 3 -- the arena (in the aux BO, behind the weights)
// ==========================================================================
/// The a/b tile's alpha | beta floats into the arena's two-word holes:
/// iter token, dim2 alpha|beta, dim1 head, dim0 the two words of one f32.
void _receive_ab(npu_sequence* seq, const gdn_layout& t) {
    seq->npu_dma_memcpy_nd(
        sizeof(bf16), aux_arg_id, S2MM, conv_tile, bd_11, it_channel_1,
        {0, 0, 0, (uint32_t)(t.arena_offset + t.head_dim)},
        {(uint32_t)t.L, 2, (uint32_t)t.arena_heads, 2},
        {(uint32_t)t.arena_block, (uint32_t)t.triplet_stride,
         (uint32_t)((size_t)t.L * t.arena_block), 1},
        -1, 0, true
    );
}

/// The conv tile's k|v|q packets into the arena's three sub-blocks. v_heads,
/// not v_heads_padded: the pad slots carry alpha and beta alone.
void _receive_arena(npu_sequence* seq, const gdn_layout& t) {
    seq->npu_dma_memcpy_nd(
        sizeof(bf16), aux_arg_id, S2MM, arena_in_tile, bd_4, it_channel_0,
        {0, 0, 0, (uint32_t)t.arena_offset},
        {(uint32_t)t.L, (uint32_t)t.v_heads, 3, (uint32_t)t.head_dim},
        {(uint32_t)t.arena_block, (uint32_t)((size_t)t.L * t.arena_block),
         (uint32_t)t.triplet_stride, 1},
        -1, 0, true
    );
}

/// The finished arena to the delta cores, one linear run (head-major already).
void _send_arena_to_delta(npu_sequence* seq, const gdn_layout& t) {
    seq->npu_dma_memcpy_nd(
        sizeof(bf16), aux_arg_id, MM2S, state_tile, bd_4, it_channel_1,
        {0, 0, 0, (uint32_t)t.arena_offset},
        {1, 1, 1, (uint32_t)((size_t)t.v_heads * t.L * t.arena_block)},
        {0, 0, 0, 1},
        -1, 0, false, no_cache
    );
}

// ==========================================================================
// arg 3 and arg 4 -- the small weights and the two carried states
// ==========================================================================
/// Conv taps + ssm_norm as one run, first on IT5 MM2S ch1 (the memtile chain
/// is taps, ssm_norm, conv cache).
void _send_conv_weights(npu_sequence* seq, const gdn_layout& t) {
    seq->npu_dma_memcpy_nd(
        sizeof(bf16), aux_arg_id, MM2S, conv_tile, bd_2, it_channel_1,
        {0, 0, 0, 0},
        {1, 1, 1, (uint32_t)t.aux_w_words},
        {0, 0, 0, 1},
        -1, 0, true, no_cache
    );
    seq->npu_dma_wait(conv_tile, MM2S, it_channel_1);
}

/// The incoming conv window, behind the taps on the same channel.
void _move_conv_cache(npu_sequence* seq, const gdn_layout& t) {
    seq->npu_dma_memcpy_nd(
        sizeof(bf16), kv_arg_id, MM2S, conv_tile, bd_2, it_channel_1,
        {0, 0, 0, 0},
        {1, 1, 1, (uint32_t)t.conv_words},
        {0, 0, 0, 1},
        -1, 0, true, no_cache
    );
    seq->npu_dma_wait(conv_tile, MM2S, it_channel_1);
}

/// Every accept length's conv window, one run (L + K - 2 pre-conv rows).
void _receive_conv_out(npu_sequence* seq, const gdn_layout& t) {
    seq->npu_dma_memcpy_nd(
        sizeof(bf16), aux_arg_id, S2MM, conv_tile, bd_14, it_channel_0,
        {0, 0, 0, (uint32_t)t.conv_out_offset},
        {1, 1, 1, (uint32_t)t.conv_out_words},
        {0, 0, 0, 1},
        -1, 0, true, no_cache
    );
}

/// S in, one linear run; nothing comes back (the host replays it).
void _move_s(npu_sequence* seq, const gdn_layout& t) {
    seq->npu_dma_memcpy_nd(
        sizeof(bf16), kv_arg_id, MM2S, state_tile, bd_2, it_channel_0,
        {0, 0, 0, (uint32_t)t.s_offset},
        {1, 1, 1, (uint32_t)t.s_words},
        {0, 0, 0, 1},
        -1, 0, false, no_cache
    );
}

// ==========================================================================
// arg 1 -- the weight rounds
// ==========================================================================
/// One projection's weight stream, 512 output rows per round. `w_words` is a
/// bf16 word offset: a byte offset reads past the BO and dequantises to NaN.
void _move_weights(npu_sequence* seq, size_t Dout, size_t Din, size_t w_words) {
    const int      m              = 32;
    const int      k              = 256;
    const uint32_t columns        = 4;
    const uint32_t a_block_size   = (uint32_t)q4k_words(m * k);
    const uint32_t blocks_per_row = (uint32_t)(Din / k);
    const uint32_t cores          = columns * 4;
    assert(Dout % (m * cores) == 0 && Dout / m / cores > 0);
    const size_t rounds = Dout / m / cores;

    for (size_t round = 0; round < rounds; round++) {
        const uint32_t bd_offset = (uint32_t)(round % 2) * 8;
        for (uint32_t col = 0; col < columns; col++) {
            seq->npu_dma_memcpy_nd(
                sizeof(bf16), proj_arg_id, MM2S, mvm_tiles[col],
                npu_bd_id(bd_1 + bd_offset), it_channel_0,
                {0, 0, 0, (uint32_t)((round * cores + col * 4) * a_block_size *
                                         blocks_per_row + w_words)},
                {1, 1, 1, 2 * blocks_per_row * a_block_size},
                {0, 0, 0, 1},
                -1, 0, true, aggressive_cache
            );
            seq->npu_dma_memcpy_nd(
                sizeof(bf16), proj_arg_id, MM2S, mvm_tiles[col],
                npu_bd_id(bd_2 + bd_offset), it_channel_1,
                {0, 0, 0, (uint32_t)((round * cores + col * 4 + 2) * a_block_size *
                                         blocks_per_row + w_words)},
                {1, 1, 1, 2 * blocks_per_row * a_block_size},
                {0, 0, 0, 1},
                -1, 0, true, aggressive_cache
            );
        }
        // round n reuses round n-2's BD ids; the wait for n-1 makes that safe
        if (round > 0)
            for (uint32_t col = 0; col < columns; col++) {
                seq->npu_dma_wait(mvm_tiles[col], MM2S, it_channel_0);
                seq->npu_dma_wait(mvm_tiles[col], MM2S, it_channel_1);
            }
    }
    for (uint32_t col = 0; col < columns; col++) {
        seq->npu_dma_wait(mvm_tiles[col], MM2S, it_channel_0);
        seq->npu_dma_wait(mvm_tiles[col], MM2S, it_channel_1);
    }
}

/// `reps` tokens' a/b weight sets, bias block first every time (no prologue BD,
/// so the ping/pong parity never drifts across dispatches). reps > 1 repeats
/// the one BD (the iteration dim); the caller waits for it.
void _move_alpha_beta_weights(npu_sequence* seq, const gdn_layout& t, uint32_t reps) {
    const uint32_t total_blocks = 1 + (uint32_t)(((size_t)t.ab_out / 32) *
                                                 ((size_t)t.D / 256));
    seq->npu_dma_memcpy_nd(
        sizeof(bf16), aux_arg_id, MM2S, conv_tile, npu_bd_id(bd_13), it_channel_0,
        {0, 0, 0, (uint32_t)t.ab_bias_offset},
        {reps, 1, 1, (uint32_t)t.ab_block_words * total_blocks},
        {0, 0, 0, 1},
        -1, 0, true, aggressive_cache
    );
}

/// QWEN35_VERIFY_AB_V1=1: the previous form, one a/b send and wait per token
/// ahead of the qkv rounds.
bool ab_v1() {
    static const bool v = [] { const char* e = std::getenv("QWEN35_VERIFY_AB_V1"); return e && e[0] == '1'; }();
    return v;
}

/// QWEN35_VERIFY_GDN_ZLATE=1: the z rounds after the arena send. Issuing a
/// weight round blocks once the channel queue is full, so z ahead of the arena
/// wait holds the delta step until z is nearly streamed.
bool z_late() {
    static const bool v = [] { const char* e = std::getenv("QWEN35_VERIFY_GDN_ZLATE"); return e && e[0] == '1'; }();
    return v;
}

} // namespace

// ==========================================================================
// the pass
// ==========================================================================
void gen_gdn_seq(npu_sequence* seq, const gdn_layout& t, size_t x_in, size_t x_out) {
    seq->clear_cmds();

    // reads first, then the states, then the weight rounds (header rules 1-4)
    _send_hidden_states(seq, t, x_in);
    _send_rms_weights(seq, t);
    _receive_ab(seq, t);
    _receive_arena(seq, t);
    _receive_layer_out(seq, t, x_out);
    _receive_conv_out(seq, t);
    _move_s(seq, t);
    _send_conv_weights(seq, t);
    _move_conv_cache(seq, t);
    if (ab_v1()) {
        for (int tok = 0; tok < t.L; tok++) {
            _move_alpha_beta_weights(seq, t, 1);
            seq->npu_dma_wait(conv_tile, MM2S, it_channel_0);
        }
    } else {
        // all L sets as one repeated BD, streaming beside the qkv and z rounds
        _move_alpha_beta_weights(seq, t, (uint32_t)t.L);
    }
    _move_weights(seq, t.qkv_out, t.D, t.w_qkv);
    if (!z_late()) _move_weights(seq, t.z_out, t.D, t.w_z);
    if (!ab_v1()) seq->npu_dma_wait(conv_tile, MM2S, it_channel_0);
    // the arena is complete once the triplets and the a/b scatter drain
    seq->npu_dma_wait(arena_in_tile, S2MM, it_channel_0);
    seq->npu_dma_wait(conv_tile,     S2MM, it_channel_1);
    _send_arena_to_delta(seq, t);
    if (z_late()) _move_weights(seq, t.z_out, t.D, t.w_z);
    _move_weights(seq, t.D, t.z_out, t.w_o);
    // the conv window: released only after all L windows were taken
    seq->npu_dma_wait(conv_tile, S2MM, it_channel_0);
    _move_weights(seq, 2 * (size_t)t.I, t.D, t.w_upgate);
    _move_weights(seq, t.D, t.I, t.w_down);
    // h2, the end of the pass
    seq->npu_dma_wait(xyr_tile, S2MM, it_channel_1);

    seq->cmds2seq();
}

} // namespace q35v
