// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#ifndef __AIE_ARRAY_LAYOUT_H__
#define __AIE_ARRAY_LAYOUT_H__

#include "typedef.hpp"
#include "model_spec.h"

// calculate the number of repeats of x;
// Each round, the MVM engine computes QKV_ROW_BLOCK_SIZE * MVM_CORES of rows for the output;
constexpr int MVM_CORES = 16;
// The two mvms proj_main() runs off the one resident x: the fused qkv
// projection and the output gate z. Their sum must equal the `replays` of the
// matching x_replay_phase in iron/layer_aie.py -- nothing cross-checks the two
// files, and the engine parks on the x acquire if they disagree.
//
// z reduces over the same MODEL_DIM as qkv and lands in the same replay
// buffer, so it costs a longer replay rather than a second phase. That is the
// whole reason it is the cheapest stage to add: o_proj and the MLP reduce over
// DQ and INTERMEDIATE_SIZE and each need a phase of their own.
//
// O_DOWN_REPEATS is that phase's count for o_proj, which is MODEL_DIM rows over
// K = DQ. down_proj shares the constant because it is the same output width.
constexpr int QKV_ONLY_REPEATS = (DQ + DK + DV) / MVM_CORES / QXNX_ROW_BLOCK_SIZE;  // 10 (Muse: k|v|q)
constexpr int Z_REPEATS         = DQ / MVM_CORES / QXNX_ROW_BLOCK_SIZE;             // 8
constexpr int QKV_REPEATS       = QKV_ONLY_REPEATS + Z_REPEATS;                     // 18
constexpr int O_DOWN_REPEATS = MODEL_DIM / MVM_CORES / QXNX_ROW_BLOCK_SIZE;         // 13
constexpr int UP_GATE_REPEATS = (2 * INTERMEDIATE_SIZE) / MVM_CORES / QXNX_ROW_BLOCK_SIZE;

// The two ping/pong chains in proj_main.cc are static across invocations, so
// what has to stay even is the *sum* over every mvm the kernel runs, not each
// term. Three different Ks now appear -- MODEL_DIM, DQ and INTERMEDIATE_SIZE --
// so the x-slice total is a sum of products rather than one.
//
// Muse-Glimmer-1.5-30B (D 6656, DQ 4096, I 19968):
//   row blocks  18 (qkv|z) + 13 (o) + 78 (up|gate) + 13 (down)      = 122
//   x slices    18*26 + 13*16 + 78*26 + 13*78 = 468+208+2028+1014   = 3718
//
// O_DOWN_REPEATS covers both o_proj and down_proj: same output width, different
// K.
static_assert(QKV_REPEATS * MVM_CORES * QXNX_ROW_BLOCK_SIZE == DQ + DK + DV + DQ,
              "qkv|z must be whole row-block rounds");
constexpr int TOTAL_ROW_BLOCKS = QKV_REPEATS + O_DOWN_REPEATS
                               + UP_GATE_REPEATS + O_DOWN_REPEATS;
constexpr int TOTAL_X_SLICES   = QKV_REPEATS     * (MODEL_DIM / QXNX_COL_BLOCK_SIZE)
                               + O_DOWN_REPEATS  * (DQ / QXNX_COL_BLOCK_SIZE)
                               + UP_GATE_REPEATS * (MODEL_DIM / QXNX_COL_BLOCK_SIZE)
                               + O_DOWN_REPEATS  * (INTERMEDIATE_SIZE / QXNX_COL_BLOCK_SIZE);

constexpr int M_PER_ROUND = QXNX_ROW_BLOCK_SIZE * MVM_CORES;
static_assert(TOTAL_ROW_BLOCKS % 2 == 0 && TOTAL_X_SLICES % 2 == 0,
              "proj_main's ping/pong selectors are static across invocations, so "
              "the y and x counts per call must be even");

// The y tree's ids are one-hot, and that is load-bearing -- see the pkt_ids
// comment in iron/proj_tile.py. Keep in step with proj_pkt_id in
// iron/constants.py; the kernel writes these into the payload, so a change here
// is not local to this file.
constexpr int pkt_id_to_rms      = 2;    // o
constexpr int pkt_id_to_rope     = 4;    // qkv
constexpr int pkt_id_to_aux      = 8;    // z
constexpr int pkt_id_to_glu      = 16;   // up|gate

// The ids the rms kernel stamps on its y rows, one per phase. Keep in step with
// rms_pkt_id in iron/constants.py; the kernel writes these into the payload, so
// a change here is not local to this file.
constexpr int pkt_id_rms_to_proj = 0;   // phase 1, the input norm     -> MT[2]
constexpr int pkt_id_rms_to_st   = 1;   // phase 2, the post-attn norm -> MT[2]
constexpr int pkt_id_rms_to_out  = 4;   // phase 3, h2, no norm        -> IT[2]


constexpr bfloat16 exp_scale = 1.44269504089;
constexpr int W_SLICE_SIZE = 512;
constexpr int Q4_WEIGHTS_COUNT = W_SLICE_SIZE * 2;
constexpr int Q8_WEIGHTS_COUNT = W_SLICE_SIZE;
// The MVM cores hold a whole weight block's rows at once: one column of a block
// is exactly PARALLEL_ROWS elements, so this is a layout constant tied to the
// block shape, not a tuning knob.
constexpr int PARALLEL_ROWS = QXNX_ROW_BLOCK_SIZE;
// proj related

constexpr int Q4_COL_PER_SLICE = W_SLICE_SIZE / PARALLEL_ROWS * 2;
constexpr int Q8_COL_PER_SLICE = W_SLICE_SIZE / PARALLEL_ROWS;

#endif // __AIE_ARRAY_LAYOUT_H__