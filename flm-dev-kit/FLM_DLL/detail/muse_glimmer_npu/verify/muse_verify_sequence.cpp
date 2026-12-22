// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file verify/muse_verify_sequence.cpp
/// \brief the 8-row verify layer pass, descriptor for descriptor (see the header).
///
/// Every helper is `verify_layer`'s method of the same name; only the KV block offsets differ.
#include "muse_verify_sequence.hpp"

#include "../muse_glimmer_model_def.hpp"

#include <algorithm>
#include <cassert>
#include <stdexcept>
#include <string>

namespace muse_verify {

namespace {
// the vl app's floorplan (FLM_Xclbin/MuseGlimmer/verify_layer/host/verify_layer.hpp)
constexpr npu_tiles xyr_tile = IT2;     // x in, norm weights in, h2 out
constexpr npu_tiles rope_tile = IT3;    // cos/sin + qk-norm weights in
constexpr npu_tiles mvm_tiles[4] = {IT0, IT1, IT6, IT7};
constexpr int attn_cus = 4;
constexpr int attn_cols = 2;
// {row, col} of the score (qk) and value (kv) cores, the RTP owners
constexpr int attn_qk_rc[attn_cus][2] = {{2, 4}, {4, 4}, {2, 5}, {4, 5}};
constexpr int attn_kv_rc[attn_cus][2] = {{3, 4}, {5, 4}, {3, 5}, {5, 5}};
// each attention column's shim: K / V append in (S2MM ch0 / ch1), replay out (MM2S ch0 / ch1)
constexpr npu_tiles attn_shims[attn_cols] = {IT4, IT5};
constexpr int L_CHUNK = 16;
constexpr int ATTN_G = 1;   // the vl app's ATTN_G: rows scored per replayed chunk

constexpr int x_arg_idx = 0;
constexpr int w_proj_arg_idx = 1;
constexpr int w_rms_arg_idx = 2;
constexpr int w_rope_arg_idx = 3;
constexpr int kv_cache_arg_idx = 4;

void wait_proj_weights(npu_sequence* seq) {
    for (uint32_t col = 0; col < 4; col++) {
        seq->npu_dma_wait(mvm_tiles[col], MM2S, it_channel_0);
        seq->npu_dma_wait(mvm_tiles[col], MM2S, it_channel_1);
    }
}

/// One round = 16 proj cores x 32 rows. Per round and proj shim (cols 0, 1, 6, 7) channel 0 streams row
/// blocks round * 16 + col * 4 + {0, 1}, channel 1 + {2, 3}. The BD ids alternate between two sets so
/// round r + 1 can be posted while round r is still streaming. w_offset is in bytes.
void move_weights_q4k(npu_sequence* seq, size_t Dout, size_t Din, size_t w_offset) {
    const uint32_t a_block_size = (uint32_t)(muse_glimmer_desc::Q4K_BLOCK_BYTES / sizeof(bf16));
    const uint32_t blocks_per_row = (uint32_t)(Din / 256);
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
        if (round > 0) wait_proj_weights(seq);
    }
    wait_proj_weights(seq);
}

/// The RoPE tile sends each new row's K and V per column and per plane, with its own packet id each, so
/// column c's shim takes K on S2MM ch0 and V on ch1: rows P .. P + R - 1 of that column's K / V block.
void append_kv(npu_sequence* seq, const muse_glimmer_desc& desc, int P, uint32_t MAX_L) {
    const size_t cr = desc.kv_col_row();
    const npu_bd_id append_bd[2] = {bd_3, bd_4};
    for (int c = 0; c < attn_cols; c++) {
        for (int kv = 0; kv < 2; kv++) {
            const size_t off = desc.kv_block_offset(c, kv, MAX_L) + (size_t)P * cr;
            seq->npu_dma_memcpy_nd(sizeof(bf16), kv_cache_arg_idx, S2MM, attn_shims[c], append_bd[kv],
                kv == 0 ? it_channel_0 : it_channel_1,
                {0, 0, 0, (uint32_t)off}, {1, 1, (uint32_t)R, (uint32_t)cr},
                {0, 0, (uint32_t)cr, 1}, -1, 0, true);
        }
    }
}

/// The context out of the cache into the two attention columns, in chunks of 16 rows starting at s0:
/// ceil(l_max / 16) chunks, the count both attention kernels walk. The CUs score ATTN_G rows per pass
/// over the context, so the walk is repeated R / ATTN_G times in the queue's repeat count (size[0]).
/// The rows are contiguous, so past 1024 chunks (the 10-bit chunk axis; only global layers get there,
/// above ~16k context) the same bytes go as one linear transfer.
void replay_kv(npu_sequence* seq, const muse_glimmer_desc& desc, int s0, int l_max, uint32_t MAX_L) {
    static_assert(R % ATTN_G == 0, "ATTN_G must divide R");
    const size_t cr = desc.kv_col_row();
    const uint32_t replays = (uint32_t)(R / ATTN_G);
    const uint32_t chunks = (uint32_t)((l_max + L_CHUNK - 1) / L_CHUNK);
    assert(replays < 64);
    // the last block's over-read lands in the zero tail
    assert((size_t)s0 + (size_t)chunks * L_CHUNK <= (size_t)MAX_L + muse_glimmer_desc::KV_TAIL_ROWS);
    const npu_bd_id replay_bd[2] = {bd_0, bd_1};
    for (int c = 0; c < attn_cols; c++) {
        for (int kv = 0; kv < 2; kv++) {
            const size_t off = desc.kv_block_offset(c, kv, MAX_L) + (size_t)s0 * cr;
            // no_cache: rows the append wrote earlier in this same run
            if (chunks <= 1023) {
                seq->npu_dma_memcpy_nd(sizeof(bf16), kv_cache_arg_idx, MM2S, attn_shims[c], replay_bd[kv],
                    kv == 0 ? it_channel_0 : it_channel_1,
                    {0, 0, 0, (uint32_t)off}, {replays, chunks, (uint32_t)L_CHUNK, (uint32_t)cr},
                    {0, (uint32_t)(L_CHUNK * cr), (uint32_t)cr, 1}, -1, 0, false, no_cache);
            } else {
                seq->npu_dma_memcpy_nd(sizeof(bf16), kv_cache_arg_idx, MM2S, attn_shims[c], replay_bd[kv],
                    kv == 0 ? it_channel_0 : it_channel_1,
                    {0, 0, 0, (uint32_t)off}, {replays, 1, 1, (uint32_t)((size_t)chunks * L_CHUNK * cr)},
                    {0, 0, 0, 1}, -1, 0, false, no_cache);
            }
        }
    }
}
} // namespace

size_t rope_words(const muse_glimmer_desc& d) { return (size_t)R * d.RoPE_DIM + 2 * (size_t)d.DH; }

uint32_t attn_word(const muse_glimmer_desc& d, int P, bool sliding, int* s0_out) {
    // Row t sits at position P + t. On a sliding layer it sees keys [P + t - (W - 1), P + t]. The replay
    // streams from the first row any row needs, s0 = max(0, P - (W - 1)), and row t masks the streamed keys
    // before its own window start: j < (P + t - (W - 1)) - s0 = t - a, with
    // a = (W - 1) - P + s0 = min(R, max(0, W - 1 - P)) (a >= R masks nothing). Global layers: s0 0,
    // nothing masked.
    const int W = (int)d.sliding_window;
    int s0 = 0, a = R;
    if (sliding) {
        s0 = std::max(0, P - (W - 1));
        a = std::min(R, std::max(0, W - 1 - P));
    }
    const uint32_t l_max = (uint32_t)(P - s0 + R);
    assert(l_max < (1u << 24));
    if (s0_out) *s0_out = s0;
    return l_max | ((uint32_t)a << 24);
}

/// The whole pass. The order matters in two places:
///  - the replay is posted only after the append has landed (same shims, so npu_dma_wait orders them),
///    and only after phase 1's weights: the CUs need the new q / k / v before they can take any context;
///  - o's weights go after the replay: o needs the attention output, and a weight round the array cannot
///    consume yet would block the host before it posts the replay the array is waiting for.
void gen_verify_seq(npu_sequence* seq, const muse_glimmer_desc& desc, int P, bool sliding, uint32_t MAX_L) {
    if (!fits(P, MAX_L)) throw std::runtime_error("muse_verify: a pass at " + std::to_string(P) + " does not fit " + std::to_string(MAX_L));
    const muse_glimmer_layer_def& Wd = desc.layer;
    const uint32_t D = desc.D;
    int s0 = 0;
    const uint32_t word = attn_word(desc, P, sliding, &s0);
    const int l_max = (int)(word & 0xFFFFFF);
    seq->clear_cmds();

    // the packed attention word, one per score / value core
    for (int i = 0; i < attn_cus; i++) {
        seq->rtp_write(get_tile(attn_qk_rc[i][0], attn_qk_rc[i][1]), vl_rtp::qk, word);
        seq->rtp_write(get_tile(attn_kv_rc[i][0], attn_kv_rc[i][1]), vl_rtp::kv, word);
    }

    // x, all rows in one transfer (packet 0: the rms tile splits it back into rows)
    seq->npu_dma_memcpy_nd(sizeof(bf16), x_arg_idx, MM2S, xyr_tile, bd_0, it_channel_0,
        {0, 0, 0, 0}, {1, 1, 1, (uint32_t)(R * D)}, {0, 0, 0, 1}, 0, 0, false, aggressive_cache);
    // the 4 norm weights, one D per norm as the rms tile asks for them (packet 0, told apart from x by the
    // tile-side channel)
    seq->npu_dma_memcpy_nd(sizeof(bf16), w_rms_arg_idx, MM2S, xyr_tile, bd_1, it_channel_1,
        {0, 0, 0, 0}, {1, 1, 1, 4 * D}, {0, 0, 0, 1}, 0, 0, false, aggressive_cache);
    // cos | sin per row, q_norm, k_norm; no_cache: rewritten every pass
    seq->npu_dma_memcpy_nd(sizeof(bf16), w_rope_arg_idx, MM2S, rope_tile, bd_3, it_channel_0,
        {0, 0, 0, 0}, {1, 1, 1, (uint32_t)rope_words(desc)}, {0, 0, 0, 1}, -1, 0, false, no_cache);

    append_kv(seq, desc, P, MAX_L);

    // h2, the layer output, behind the input rows. D does not fit one 10-bit dimension once bf16 sizes
    // are halved, so a row is 4 x D/4.
    assert(D % 4 == 0 && D / 4 <= 2048);
    seq->npu_dma_memcpy_nd(sizeof(bf16), x_arg_idx, S2MM, xyr_tile, bd_6, it_channel_1,
        {0, 0, 0, (uint32_t)(R * D)}, {1, (uint32_t)R, 4, D / 4},
        {0, D, D / 4, 1}, -1, 0, true);

    // phase 1: K dup | V dup | Q | output gate, one contiguous region of the blob
    move_weights_q4k(seq, desc.kvqg_stride(), D, Wd.attn_k.offset);

    // the append, waited on per column and per plane
    for (int c = 0; c < attn_cols; c++) {
        seq->npu_dma_wait(attn_shims[c], S2MM, it_channel_0);   // K
        seq->npu_dma_wait(attn_shims[c], S2MM, it_channel_1);   // V
    }
    replay_kv(seq, desc, s0, l_max, MAX_L);

    move_weights_q4k(seq, D, desc.DQ, Wd.attn_output.offset);
    move_weights_q4k(seq, 2 * (size_t)desc.ffn_width, D, Wd.ffn_up.offset);
    move_weights_q4k(seq, D, desc.ffn_width, Wd.ffn_down.offset);

    seq->npu_dma_wait(xyr_tile, S2MM, it_channel_1);
    seq->cmds2seq();
}

} // namespace muse_verify
