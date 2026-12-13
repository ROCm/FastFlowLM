// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file verify/attn_sequence.cpp
/// \brief The gated full-attention verify pass, descriptor for descriptor.
///
/// Every helper is `decoding_layer`'s method of the same name; only the
/// argument offsets differ (see the header).
#include "attn_sequence.hpp"

#include "../qwen3_5vl_model_def.hpp"
#include "weight_desc.hpp"

#include <cassert>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace q35v {

using namespace attn_tiles;

namespace {
size_t q4k_bytes(size_t elems) { return get_quantization_byte_size(elems, flm_q4k); }
} // namespace

// ==========================================================================
// geometry
// ==========================================================================
attn_layout attn_layout::build(qwen3_5vl_desc& desc, int L, int MAX_L, int attn_g) {
    auto bad = [](const std::string& m) {
        throw std::runtime_error("q35v::attn_layout: " + m);
    };
    auto& a = *static_cast<qwen3_5vl_attn_layer*>(desc.weight_desc[desc.attn_idx].get());

    attn_layout t;
    t.L        = L;
    t.ATTN_G   = attn_g;
    t.D        = (int)desc.D;
    t.I        = (int)desc.intermediate_size;
    t.DH       = (int)desc.DH;
    t.DQ       = (int)desc.DQ;
    t.DK       = (int)desc.DK;
    t.DV       = (int)desc.DV;
    t.qkv_out  = t.DQ + t.DK + t.DV;
    t.kv_heads_per_column = 2;   // two columns x two CUs x one kv head
    t.rope_dim = (int)desc.RoPE_DIM;
    t.MAX_L    = MAX_L;

    t.w_qkv    = a.attn_q.offset / sizeof(bf16);
    t.w_z      = a.attn_gate.offset / sizeof(bf16);
    t.w_o      = a.attn_output.offset / sizeof(bf16);
    t.w_upgate = a.ffn_up.offset / sizeof(bf16);
    t.w_down   = a.ffn_down.offset / sizeof(bf16);
    // q|k|v must be one fused projection, the gate right behind it
    const size_t qkv_bytes = q4k_bytes((size_t)t.DQ * t.D) + q4k_bytes((size_t)t.DK * t.D) +
                             q4k_bytes((size_t)t.DV * t.D);
    if (a.attn_k.offset != a.attn_q.offset + q4k_bytes((size_t)t.DQ * t.D) ||
        a.attn_v.offset != a.attn_k.offset + q4k_bytes((size_t)t.DK * t.D) ||
        a.attn_gate.offset != a.attn_q.offset + qkv_bytes)
        bad("q, k, v and the gate are not back to back in the weight BO");

    t.rms_offset = a.input_layer_norm.offset / sizeof(bf16);
    if (t.rms_offset != 0 ||
        a.post_attntion_norm.offset != a.input_layer_norm.offset + (size_t)t.D * sizeof(bf16))
        bad("the two norms are not one 2*D run at the start of the rms BO");

    t.rope_words = (size_t)L * (size_t)t.rope_dim + 2 * (size_t)t.DH;
    t.kv_words   = desc.get_kv_cache_size((uint32_t)MAX_L);

    if (desc.num_kv_heads != 4)            bad("the design is two columns x two kv heads");
    if (2 * t.kv_heads_per_column * (int)(desc.num_heads / desc.num_kv_heads) * t.DH != t.DQ)
        bad("the two attention columns do not cover DQ");
    for (int d : {t.DQ, t.DK, t.DV})
        if (d % 512 != 0)                  bad("q, k or v is not a whole 512-row round");
    for (int dout : {t.qkv_out, t.DQ, t.D, 2 * t.I})
        if (dout % (32 * 16) != 0)         bad("a projection's output width is not a whole 512-row round");
    if (attn_g < 1 || L % attn_g != 0)     bad("ATTN_G must divide L");
    if (L < 1 || L >= 64)                  bad("L must be 1 .. 63 (the replay's repeat is 6 bits)");
    if (t.D % 4 != 0 || t.D / 4 > 2048)    bad("h2 rows do not split into four BD runs");
    if (t.kv_heads_per_column * t.DH > 1023 * 2) bad("a column's kv width overflows a BD dim");
    if (t.rope_dim % 2 != 0)               bad("rope_dim is odd");
    return t;
}

bool attn_layout::fits(int ctx) const {
    if (ctx < 0 || ctx + L > MAX_L) return false;
    const int rows = (ctx + L + L_CHUNK - 1) / L_CHUNK * L_CHUNK;
    return rows <= MAX_L && rows / L_CHUNK <= CHUNKS_LIMIT;
}

namespace {

/// The pass's key count, ctx + L, to all eight cores; they derive each token's
/// count and the chunk count (which must equal the replay's) from it.
void _write_attn_L(npu_sequence* seq, int ctx, const attn_layout& t, const attn_rtp& rtp) {
    const uint32_t l_max = (uint32_t)(ctx + t.L);
    for (int c = 0; c < 4; c++) {
        seq->rtp_write(attn_qk_tiles[c], rtp.qk, l_max);
        seq->rtp_write(attn_kv_tiles[c], rtp.kv, l_max);
    }
}

void _send_hidden_states(npu_sequence* seq, const attn_layout& t, size_t x_in) {
    seq->npu_dma_memcpy_nd(
        sizeof(bf16), x_arg_id, MM2S, xyr_tile, bd_0, it_channel_0,
        {0, 0, 0, (uint32_t)x_in},
        {1, 1, 1, (uint32_t)((size_t)t.L * t.D)},
        {0, 0, 0, 1},
        0, 0, false, aggressive_cache
    );
}

/// Both norms as one stream; the w BD fires exactly twice per pass.
void _send_rms_weights(npu_sequence* seq, const attn_layout& t) {
    seq->npu_dma_memcpy_nd(
        sizeof(bf16), rms_arg_id, MM2S, xyr_tile, bd_1, it_channel_1,
        {0, 0, 0, (uint32_t)t.rms_offset},
        {1, 1, 1, (uint32_t)(2 * t.D)},
        {0, 0, 0, 1},
        0, 0, false, aggressive_cache
    );
}

/// The rope block, once per pass; no_cache because cos|sin change every pass.
void _send_rope_weights(npu_sequence* seq, const attn_layout& t) {
    seq->npu_dma_memcpy_nd(
        sizeof(bf16), rope_arg_id, MM2S, attn_tile, bd_3, it_channel_0,
        {0, 0, 0, 0},
        {1, 1, 1, (uint32_t)t.rope_words},
        {0, 0, 0, 1},
        -1, 0, false, no_cache
    );
}

/// k on S2MM ch0 and v on ch1 of each column's shim, one row per token.
void _receive_kv_cache(npu_sequence* seq, const attn_layout& t, int ctx) {
    const uint32_t width = (uint32_t)(t.kv_heads_per_column * t.DH);
    assert(t.v_at(ctx + t.L - 1) + (size_t)t.DV <= t.kv_words);
    for (int c = 0; c < 2; c++) {
        const size_t head_off = (size_t)c * width;
        seq->npu_dma_memcpy_nd(
            sizeof(bf16), kv_arg_id, S2MM, attn_col_tiles[c], bd_3, it_channel_0,
            {0, 0, 0, (uint32_t)(t.k_at(ctx) + head_off)},
            {1, 1, (uint32_t)t.L, width},
            {0, 0, (uint32_t)t.DK, 1},
            -1, 0, true
        );
        seq->npu_dma_memcpy_nd(
            sizeof(bf16), kv_arg_id, S2MM, attn_col_tiles[c], bd_4, it_channel_1,
            {0, 0, 0, (uint32_t)(t.v_at(ctx) + head_off)},
            {1, 1, (uint32_t)t.L, width},
            {0, 0, (uint32_t)t.DV, 1},
            -1, 0, true
        );
    }
}

/// h2, L x D, each row as four runs of D/4 (a BD dim caps at 2048 bf16).
void _receive_h2(npu_sequence* seq, const attn_layout& t, size_t x_out) {
    const uint32_t inner = (uint32_t)(t.D / 4);
    seq->npu_dma_memcpy_nd(
        sizeof(bf16), x_arg_id, S2MM, xyr_tile, bd_6, it_channel_1,
        {0, 0, 0, (uint32_t)x_out},
        {1, (uint32_t)t.L, 4, inner},
        {0, (uint32_t)t.D, inner, 1},
        -1, 0, true
    );
}

/// The whole context to the two attention columns, L/ATTN_G times (the repeat
/// is the iteration dim), in L_CHUNK-row chunks; the chunk count must equal
/// the kernels' ceil((ctx + L) / L_CHUNK).
void _replay_kv_cache(npu_sequence* seq, const attn_layout& t, int ctx) {
    const int      L_CHUNK = attn_layout::L_CHUNK;
    const uint32_t width   = (uint32_t)(t.kv_heads_per_column * t.DH);
    const uint32_t chunks  = (uint32_t)((ctx + t.L + L_CHUNK - 1) / L_CHUNK);
    const uint32_t replays = (uint32_t)(t.L / t.ATTN_G);
    assert(chunks * (uint32_t)L_CHUNK <= (uint32_t)t.MAX_L);
    assert(chunks <= (uint32_t)attn_layout::CHUNKS_LIMIT);

    for (int c = 0; c < 2; c++) {
        const uint32_t head_off = (uint32_t)c * width;
        seq->npu_dma_memcpy_nd(
            sizeof(bf16), kv_arg_id, MM2S, attn_col_tiles[c], bd_0, it_channel_0,
            {0, 0, 0, (uint32_t)t.k_at(0) + head_off},
            {replays, chunks, (uint32_t)L_CHUNK, width},
            {0, (uint32_t)(L_CHUNK * t.DK), (uint32_t)t.DK, 1},
            // no_cache: the append wrote these rows earlier in this sequence
            -1, 0, false, no_cache
        );
        seq->npu_dma_memcpy_nd(
            sizeof(bf16), kv_arg_id, MM2S, attn_col_tiles[c], bd_1, it_channel_1,
            {0, 0, 0, (uint32_t)t.v_at(0) + head_off},
            {replays, chunks, (uint32_t)L_CHUNK, width},
            {0, (uint32_t)(L_CHUNK * t.DV), (uint32_t)t.DV, 1},
            -1, 0, false, no_cache
        );
    }
}

/// One projection's weight stream, 512 output rows per round; `w_words` in
/// bf16 words.
void _move_weights(npu_sequence* seq, size_t Dout, size_t Din, size_t w_words) {
    const int      m              = 32;
    const int      k              = 256;
    const uint32_t columns        = 4;
    const uint32_t a_block_size   = (uint32_t)(q4k_bytes(m * k) / sizeof(bf16));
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

} // namespace

// ==========================================================================
// the pass
// ==========================================================================
namespace {
/// QWEN35_VERIFY_ATTN_ZLATE=1: the z rounds after the replay is issued, so the
/// append waits (and the replay behind them) do not queue behind z.
bool attn_z_late() {
    static const bool v = [] { const char* e = std::getenv("QWEN35_VERIFY_ATTN_ZLATE"); return e && e[0] == '1'; }();
    return v;
}
} // namespace

void gen_attn_seq(npu_sequence* seq, const attn_layout& t, int ctx,
                  size_t x_in, size_t x_out, const attn_rtp& rtp) {
    if (!t.fits(ctx))
        throw std::runtime_error("q35v::gen_attn_seq: a pass at context " + std::to_string(ctx) +
                                 " does not fit a cache of " + std::to_string(t.MAX_L) + " rows");
    if (rtp.qk == 0 || rtp.kv == 0)
        throw std::runtime_error("q35v::gen_attn_seq: RTP addresses are unset");

    seq->clear_cmds();

    _write_attn_L(seq, ctx, t, rtp);
    _send_hidden_states(seq, t, x_in);
    _send_rms_weights(seq, t);
    _send_rope_weights(seq, t);
    _receive_kv_cache(seq, t, ctx);
    _receive_h2(seq, t, x_out);

    _move_weights(seq, t.qkv_out, t.D, t.w_qkv);
    if (!attn_z_late()) _move_weights(seq, t.DQ, t.D, t.w_z);

    // the append, per column and per plane, before the replay on the same shims
    for (int c = 0; c < 2; c++) {
        seq->npu_dma_wait(attn_col_tiles[c], S2MM, it_channel_0);   // k
        seq->npu_dma_wait(attn_col_tiles[c], S2MM, it_channel_1);   // v
    }
    _replay_kv_cache(seq, t, ctx);
    if (attn_z_late()) _move_weights(seq, t.DQ, t.D, t.w_z);

    // o reduces over the gated row (Din = DQ), so it goes after the replay
    _move_weights(seq, t.D, t.DQ, t.w_o);
    _move_weights(seq, 2 * (size_t)t.I, t.D, t.w_upgate);
    _move_weights(seq, t.D, t.I, t.w_down);

    seq->npu_dma_wait(xyr_tile, S2MM, it_channel_1);

    seq->cmds2seq();
}

} // namespace q35v
