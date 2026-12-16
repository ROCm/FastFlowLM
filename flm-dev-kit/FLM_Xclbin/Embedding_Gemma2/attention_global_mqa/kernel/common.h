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

// locks of the tile above (north) and below (south)
inline void _up_lock_acquire(int lock_id){
    acquire_greater_equal(lock_id + 32, 1);
}

inline void _up_lock_release(int lock_id){
    release(lock_id + 32, 1);
}

inline void _down_lock_acquire(int lock_id){
    acquire_greater_equal(lock_id, 1);
}

inline void _down_lock_release(int lock_id){
    release(lock_id, 1);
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
constexpr int dh = 512;
// a core takes lq query rows of one head per round; a round is 128 positions x 4 heads
constexpr int halves = 1;
constexpr int rows_per_core = halves * lq;
constexpr int rows_per_round = 128;
constexpr int lk_block = 128;

// every stream moves pieces of 2304 bytes: a quarter of a q / K tile row group (16 rows x 128 dh), or one dh pair of a
// 128-key V^T block (16 dh x 128 keys). The two tiles of a row pair each receive every other K and V^T piece (the lower
// tile the even ones) and both cores read both.
constexpr int piece_bytes = 2304;
constexpr int k_pieces = dh / 128;          // pieces per 16-key K tile
constexpr int v_pieces = dh / 16;           // pieces per 128-key V^T block
constexpr int group_cores = 32;            // cores sharing the 4 streams; q step m carries core m's rows
static_assert(k_pieces * 8 == v_pieces, "K and V^T pieces of a block must pair up");

// no score scale: the model's attention scale is 1 (q_norm / k_norm stand in for 1 / sqrt(dh))

// bfp16 tiles: 8 x 8 values, each row one block of an exponent byte + 8 mantissas
constexpr int bfp16_tile_bytes = 72;
constexpr int q_bfp_bytes = (lq / 8) * (dh / 8) * bfp16_tile_bytes;

constexpr bf16 exp_scale = (bf16)1.4426950408889634f;
constexpr bf16 neg_exp_scale = (bf16)-1.4426950408889634f;

// The running max only moves when a block's max is this far above it, so exp(s - m) <= e^32: P is converted to bfp16
// with per-block exponents and l / y accumulate in fp32, so the headroom is free. With the model's scale of 1 the scores
// span tens of units, and a small step would rescale y on most blocks.
constexpr bf16 lazy_max_step = (bf16)32.0f;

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
