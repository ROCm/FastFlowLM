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

// Qwen4 vision tower attention: 16 heads of 72, every query against keys [0, L_valid).
constexpr int lq = 16;
constexpr int lk = 16;
constexpr int dh = 72;
constexpr int dhb = dh / 8;               // 9 bfp16 blocks per row (odd: 4 pairs + 1 single)
// a core takes rows_per_core query rows (halves of lq) per round; all 32 cores work on one head
constexpr int halves = 4;
constexpr int rows_per_core = halves * lq;
constexpr int lk_block = 64;               // keys per softmax block = one K buffer = one V buffer
constexpr int nkt = lk_block / lk;         // 16-key tiles per block

// bfp16 tiles: 8 x 8 values, each row one block of an exponent byte + 8 mantissas
constexpr int bfp16_tile_bytes = 72;
constexpr int q_bfp_bytes = (lq / 8) * dhb * bfp16_tile_bytes;      // 16 rows
constexpr int k_tile_bytes = (lk / 8) * dhb * bfp16_tile_bytes;     // 16 keys

constexpr bf16 exp_scale = (bf16)1.4426950408889634f;
constexpr bf16 neg_exp_scale = (bf16)-1.4426950408889634f;

// The running max only moves when a block's max is this far above it, so exp(s - m) <= e^5.5 (< 2^8).
#if defined(VA_MSUB)
constexpr bf16 lazy_max_step = (bf16)7.9375f;   // 5.5 / ln 2: scores are in base 2
#elif defined(VA_LAZY)
constexpr bf16 lazy_max_step = (bf16)VA_LAZY;
#else
constexpr bf16 lazy_max_step = (bf16)5.5f;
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
