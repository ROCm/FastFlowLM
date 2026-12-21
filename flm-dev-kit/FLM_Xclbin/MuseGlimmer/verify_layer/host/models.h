// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#ifndef __MODELS_H__
#define __MODELS_H__
#include <string>

/// Muse-Glimmer-1.5-30B text decoder: the sizes the verify layer.xclbin is
/// built for (models/muse-glimmer-30b.h, MODEL_TYPE=MUSE_GLIMMER_30B,
/// L_TOKENS rows per call). The weight blobs are the same ones the 1-row decode
/// layer reads (../dense_decoding), so the host test needs no config.json.
namespace muse_glimmer {
    constexpr int D = 6656;               // hidden size
    constexpr int DH = 128;               // head dim
    constexpr int NUM_Q_HEADS = 32;
    constexpr int NUM_KV_HEADS = 2;       // in the model
    constexpr int NUM_KV_HEADS_DUP = 4;   // on the NPU: dup head j = original head j / 2
    constexpr int DQ = NUM_Q_HEADS * DH;  // 4096
    constexpr int DG = DQ;                // sigmoid output gate rows
    constexpr int DK = NUM_KV_HEADS_DUP * DH;   // 512, K (and V) values per token in the cache
    constexpr int INTERMEDIATE = 19968;
    constexpr int ROPE_DIM = DH;          // full rotary, NEOX (rotate half)
    constexpr double ROPE_THETA = 500000.0;
    constexpr int SLIDING_WINDOW = 2048;  // a key k is seen from q while q - k < 2048
    constexpr int NUM_LAYERS = 52;
    /// layers l % 4 == 3 are full attention without RoPE, the rest sliding-window with RoPE
    inline bool is_sliding(int layer) { return layer % 4 != 3; }

    /// Byte size of the Q4_K blocks of a rows x cols matrix (32 x 256 blocks of 4736 B)
    constexpr size_t q4k_bytes(size_t rows, size_t cols) { return rows / 32 * (cols / 256) * 4736; }

    /// The proj weight regions in the DDR blob, back to back (work/pack_layer.py):
    /// phase 1 [K dup 512 | V dup 512 | Q 4096 | gate 4096] x D, o D x DQ,
    /// up/gate 2I x D ([up 256 | gate 256] per round), down D x I.
    constexpr int PHASE1_ROWS = 2 * DK + DQ + DG;   // 9216
    constexpr size_t OFF_PHASE1 = 0;
    constexpr size_t OFF_O = OFF_PHASE1 + q4k_bytes(PHASE1_ROWS, D);
    constexpr size_t OFF_UP_GATE = OFF_O + q4k_bytes(D, DQ);
    constexpr size_t OFF_DOWN = OFF_UP_GATE + q4k_bytes(2 * (size_t)INTERMEDIATE, D);
    constexpr size_t PROJ_BYTES = OFF_DOWN + q4k_bytes(D, INTERMEDIATE);

    /// rows per call; must match the L_TOKENS the xclbin was built with
#ifndef L_TOKENS
#define L_TOKENS 8
#endif
    constexpr int L_ROWS = L_TOKENS;

    inline std::string default_xclbin() { return "build/MUSE_GLIMMER_30B/xclbins/layer.xclbin"; }
}

#endif
