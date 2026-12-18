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

constexpr int lq = 16;
constexpr int lk = 16;
constexpr int dh = 256;
// a core takes rows_per_core query rows (halves of lq) per round; a round is 256 rows per q head
constexpr int halves = 2;
constexpr int rows_per_core = halves * lq;
constexpr int rows_per_round = 8 * rows_per_core;
constexpr int lk_block = 128;

// no score scale: the model's attention scale is 1 (q_norm / k_norm stand in for 1 / sqrt(dh))

// bfp16 tiles: 8 x 8 values, each row one block of an exponent byte + 8 mantissas
constexpr int bfp16_tile_bytes = 72;
constexpr int q_bfp_bytes = (lq / 8) * (dh / 8) * bfp16_tile_bytes;

// both input ports move pieces of 2304 bytes: one dh half (128) of a 16-key K tile, or 16 dh of a 128-key V^T block
// (port a the first dh half, port b the second); before them, the q of one head (8 cores x 4 pieces) per port
constexpr int piece_bytes = 2304;
constexpr int q_pieces = halves * q_bfp_bytes / piece_bytes;
constexpr int q_pieces_per_port = 8 * q_pieces;
static_assert(q_pieces * piece_bytes == halves * q_bfp_bytes, "a core's q must be whole pieces");

constexpr bf16 exp_scale = (bf16)1.4426950408889634f;
constexpr bf16 neg_exp_scale = (bf16)-1.4426950408889634f;

// The running max only moves when a block's max is this far above it, so exp(s - m) <= e^64: P is converted to bfp16
// with per-block exponents and l / y accumulate in fp32 (l, y <= ~1100 keys x e^64 x |v|, far below fp32's e^88), so the
// headroom is free. With the model's scale of 1 the scores span tens of units, and a small step would rescale y on most
// blocks; each rescale stalls the 16 cores sharing the kv broadcast.
constexpr bf16 lazy_max_step = (bf16)64.0f;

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
