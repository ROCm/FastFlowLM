// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#ifndef COMMON_H
#define COMMON_H

#include <aie_api/aie.hpp>
typedef bfloat16 bf16;

inline void _lock_acquire(int lock_id){
    acquire_greater_equal(lock_id + 48, 1);
}

inline void _lock_release(int lock_id){
    release(lock_id + 48, 1);
}

template <typename T, int M>
void zero_vectorized(T *__restrict c) {
    constexpr int r = 16; // one 256 bit store unit
    static_assert((M) % r == 0);
    const aie::vector<T, r> zeros = aie::zeros<T, r>();
    const T *__restrict c_end = c + M;
    for (; c < c_end; c += r) {
        aie::store_v(c, zeros);
    }
}

// a core takes lq query rows of one head per round (LQ: 32 or 64)
#ifndef LQ
#define LQ 64
#endif
constexpr int lq = LQ;
constexpr int dh = 64;
constexpr int row_tiles = lq / 8;
// P V works on quads of row tiles
constexpr int row_quads = lq / 32;
static_assert(lq == 32 || lq == 64, "lq: 32 or 64");
// keys come in blocks of 64 (8 key tiles of 8)
constexpr int kblk = 64;
constexpr int key_tiles = kblk / 8;

// bfp16 tiles: 8 x 8 values, each row one block of an exponent byte + 8 mantissas
constexpr int bfp16_tile_bytes = 72;
// every input stream moves pieces of one 64-key block: K [key quad 2][dh block 8][4][72] or V^T [dh tile 8][key tile 8]
// [72], 4608 bytes
constexpr int piece_bytes = kblk * dh * 9 / 8;
// a core's q: [row tile][dh block 8][72]
constexpr int q_bytes = lq * dh * 9 / 8;
static_assert(piece_bytes % q_bytes == 0, "a piece holds the q of a whole number of cores");
// each port carries the q of 8 of the group's 16 cores, then K (port a) or V^T (port b)
constexpr int q_pieces_per_port = 8 * q_bytes / piece_bytes;

// no score scale: the model's attention scale is 1 (q_norm / k_norm stand in for 1 / sqrt(dh))

constexpr bf16 exp_scale = (bf16)1.4426950408889634f;
constexpr bf16 neg_exp_scale = (bf16)-1.4426950408889634f;

// The running max only moves when a block's max is this far above it, so exp(s - m) <= e^32: P is converted to bfp16
// with per-block exponents and l / y accumulate in fp32, so the headroom is free.
constexpr bf16 lazy_max_step = (bf16)32.0f;

// Straight-line inner loops let the scheduler overlap one tile group's stores with the next group's loads and macs.
#if defined(__chess__)
#define AIE_LOOP_UNROLL_FULL [[chess::unroll_loop()]]
#define AIE_LOOP_MIN_ITERATION_COUNT(x) [[chess::min_loop_count(x)]]
#define AIE_LOOP_NO_PIPELINE
#else
#define AIE_STRINGIFY(a) #a
#define AIE_LOOP_UNROLL_FULL _Pragma("clang loop unroll(full)")
#define AIE_LOOP_MIN_ITERATION_COUNT(x) _Pragma(AIE_STRINGIFY(clang loop min_iteration_count(x)))
#define AIE_LOOP_NO_PIPELINE _Pragma("clang loop pipeline(disable)")
#endif

// Peano's CDO loader does not zero .bss, so a zero-initialized static that must
// carry its value across kernel invocations has to be forced into .data. chess's
// loader does zero .bss, so this expands to nothing there and the chess memory
// layout stays byte-identical.
#if defined(__chess__)
#define AIE_PERSIST_ZERO
#else
#define AIE_PERSIST_ZERO __attribute__((section(".data")))
#endif

#endif
