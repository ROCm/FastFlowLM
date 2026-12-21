// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file verify/muse_verify_sequence.hpp
/// \brief muse-glimmer1.5-dflash2 verify: one decoder layer over R = 8 rows (the app vl of verify.xclbin).
///
/// Port of `verify_layer::_gen_sequence()` from FLM_Xclbin/MuseGlimmer/verify_layer/host (built with
/// MODEL_TYPE=MUSE_GLIMMER_30B L_TOKENS=8 ATTN_G=1, see FLM_Xclbin/MuseGlimmer/verify_switches/build.sh),
/// descriptor for descriptor. Only the KV addressing differs: the layer runs on the decode engine's own
/// cache, so a block is MAX_L rows (desc.kv_block_offset), not the kernel test's MAX_L + 16.
///
/// Run arguments (the decode layer's buffers, except x and rope):
///   0 x     R * D rows in at 0, the layer output h2 at R * D (bf16 words of the bound slice)
///   1 proj  the layer's Q4_K blob: [k | v | q | gate] (phase 1), o, up|gate, down at desc.layer offsets
///   2 rms   [input | post_attention | pre_feedforward | post_feedforward], 4 * D bf16
///   3 rope  | cos|sin of positions P .. P + R - 1, R x RoPE_DIM | q_norm DH | k_norm DH |, rope_words()
///   4 kv    the layer's KV cache: [K col 0][K col 1][V col 0][V col 1], MAX_L rows each, then
///           KV_TAIL_ROWS zero rows
///
/// A pass with P rows cached appends rows P .. P + R - 1 and attends row t to its causal (and, on a
/// sliding layer, windowed) keys. The context is baked into the RTP word, the append address and the
/// replay length, so the sequence is rebuilt for every P.
///
/// The replay streams whole 16-row chunks from s0, so it reads up to 15 rows past P + R: into the next
/// block, or into the tail after the last one. Those keys are masked by the kernels.
#pragma once

#include <array>   // before npu_utils.hpp, which uses std::array
#include <cstddef>
#include <cstdint>

#include "npu_utils/npu_instr_utils.hpp"
#include "typedef.hpp"

struct muse_glimmer_desc;

namespace muse_verify {

/// rows per verify pass, the xclbin's L_TOKENS
constexpr int R = 8;

/// The attention cores' key-count words (rtp_addresses.txt of the vl app). verify_switches/build.sh
/// fails when the app puts them anywhere else.
struct vl_rtp {
    static constexpr uint32_t qk = 36864;   ///< RTP_L_attn_qk_core_{2,4}_{4,5}
    static constexpr uint32_t kv = 34816;   ///< RTP_L_attn_kv_core_{3,5}_{4,5}
};

/// \brief bf16 words of the rope argument: R cos|sin rows, then q_norm and k_norm
size_t rope_words(const muse_glimmer_desc& d);

/// \brief whether a pass with P rows cached fits a MAX_L-row cache
inline bool fits(int P, uint32_t MAX_L) { return P >= 0 && (uint64_t)P + R <= MAX_L; }

/// \brief the attention RTP word: bits 0..23 l_max = (P - s0) + R, the keys streamed for the last row;
///        bits 24..31 the front allowance a: row t masks streamed keys j < t - a. s0 = the first cache
///        row streamed (> 0 only once a sliding layer's window has moved).
uint32_t attn_word(const muse_glimmer_desc& d, int P, bool sliding, int* s0_out);

/// \brief emit the whole pass at P cached rows into seq
/// \param sliding RoPE layers with a window (the rope argument holds identity rows for the others)
/// \param MAX_L   the decode KV cache's rows per block
void gen_verify_seq(npu_sequence* seq, const muse_glimmer_desc& desc, int P, bool sliding, uint32_t MAX_L);

} // namespace muse_verify
