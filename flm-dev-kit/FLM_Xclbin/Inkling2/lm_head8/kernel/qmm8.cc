// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

// 8-token lm_head (the verify batch): y[token][row] = sum_k Wq8[row][k] x[token][k] for 8 tokens at once, W = Q8_0
// (int8 q and a bf16 scale per 32 k and row) streamed once. Native mmul (mac_8x8_8x8T, bfp16ebs8): an 8 row x 8 k tile
// of q (exact in bfp16: int8 q is its own mantissa) is built ONCE per tile and multiplied by the 8 tokens' x tiles
// (x resident as two bfp16 tiles per k8: hi and the residual lo, so x keeps ~14 bits); the four k8 tiles of a Q8_0
// group accumulate in one fp32 accumulator, which meets the group's row scale through the 2-limb bf16 product
// (bf16_limb::mac_f32_bf16_low, ~17 bits) into the fp32 row accumulator C[token][row].
//
// Streams (as the 1-token lm_head, FLM_Xclbin/Inkling2/lm_head): x once, then per round (32 rows per core) K / 256 weight
// blocks of 8704 B, one y buffer of 256 bf16 per round.
//   x   : [hi tiles: K/8 x 72 B][lo tiles: K/8 x 72 B]; a tile = [token 8][exponent byte, 8 int8 mantissas] (value
//         m * 2^(e - 133)), for k8 tile kt (k = 8 kt ..)
//   w   : [512 B: scales bf16 [group 8][row 32]][8192 B: q int8 [row tile rt 4][k8 tile kt 32][row 8][k 8]]
//   y   : bf16 [row tile 4][token 8][row 8] (64 bf16 per row tile)

#include <aie_api/aie.hpp>
#include "common.h"
#include "aie_kernel_utils.h"
#include "bf16_limb_math.hpp"

#ifndef LMH_D
#define LMH_D 2304
#endif
#ifndef LMH_VOCAB
#define LMH_VOCAB 201024
#endif

constexpr int M_PER_ROUND = 32 * 32;
constexpr int VOCAB_PADDED = (LMH_VOCAB + M_PER_ROUND - 1) / M_PER_ROUND * M_PER_ROUND;
constexpr int ROUNDS = VOCAB_PADDED / M_PER_ROUND;
constexpr int K_BLOCKS = LMH_D / 256;
constexpr int X_TILES_BYTES = LMH_D / 8 * 72;   // one of the two x tile sets
static_assert(LMH_D % 256 == 0);

using bfp_vec = aie::block_vector<bfp16ebs8, 64>;
static inline __attribute__((always_inline)) bfp_vec to_bfp(aie::accum<accfloat, 64> a) { return a.template to_vector<bfp16ebs8>(); }

// lane t * 8 + r = v[r]
static inline __attribute__((always_inline)) aie::vector<bf16, 64> rep8(aie::vector<bf16, 8> v) {
    aie::vector<bf16, 16> v16 = aie::concat(v, v);
    aie::vector<bf16, 32> v32 = aie::concat(v16, v16);
    return aie::concat(v32, v32);
}

constexpr int x_prod_lock = 0;
constexpr int x_cons_lock = 1;
constexpr int w_prod_lock = 2;
constexpr int w_cons_lock = 3;
constexpr int y_prod_lock = 4;
constexpr int y_cons_lock = 5;

extern "C" {
void qmm8(bf16* y_ping, bf16* y_pong, uint8_t* w_ping, uint8_t* w_pong, uint8_t* x) {
    // Peano's CDO loader does not zero .bss; keep the ping/pong selectors in .data.
#if !defined(__chess__)
    __attribute__((section(".data")))
#endif
    static bool is_y_ping = false;
#if !defined(__chess__)
    __attribute__((section(".data")))
#endif
    static bool is_w_ping = false;

    alignas(aie::vector_decl_align) float y_acc[256];

    _lock_acquire(x_cons_lock);
    for (int r = 0; r < ROUNDS; r++) {
        for (int i = 0; i < 256; i += 64) aie::store_v(y_acc + i, aie::zeros<float, 64>());
        for (int k = 0; k < K_BLOCKS; k++) {
            _lock_acquire(w_cons_lock);
            is_w_ping = !is_w_ping;
            const uint8_t* w = is_w_ping ? w_ping : w_pong;
            const bf16* sc = (const bf16*)w;
            const int8_t* qs = (const int8_t*)(w + 512);
            const uint8_t* xh = x + 32 * 72 * k;
            const uint8_t* xl = x + X_TILES_BYTES + 32 * 72 * k;
            for (int rt = 0; rt < 4; rt++) {
                aie::accum<accfloat, 64> c;
                c.from_vector(aie::load_v<64>(y_acc + 64 * rt));
                aie::block_vector_input_buffer_stream<bfp16ebs8, 64> sh((const bfp16ebs8*)xh), sl((const bfp16ebs8*)xl);
                const int8_t* q = qs + 2048 * rt;
                for (int g = 0; g < 8; g++) {
                    aie::accum<accfloat, 64> p = aie::zeros<accfloat, 64>();
#pragma clang loop unroll(full)
                    for (int kk = 0; kk < 4; kk++) {
                        aie::accum<accfloat, 64> a;
                        a.from_vector(aie::to_float(aie::load_v<64>(q + 64 * (4 * g + kk)), 0));
                        const bfp_vec wt = to_bfp(a);
                        const bfp_vec bh = sh.pop();
                        const bfp_vec bl = sl.pop();
                        p = mac_8x8_8x8T(bh, wt, p);
                        p = mac_8x8_8x8T(bl, wt, p);
                    }
                    c = bf16_limb::mac_f32_bf16_low<64>(c, p.template to_vector<float>(), rep8(aie::load_v<8>(sc + 32 * g + 8 * rt)));
                }
                aie::store_v(y_acc + 64 * rt, c.template to_vector<float>());
            }
            _lock_release(w_prod_lock);
        }
        _lock_acquire(y_prod_lock);
        is_y_ping = !is_y_ping;
        bf16* y = is_y_ping ? y_ping : y_pong;
        for (int rt = 0; rt < 4; rt++) {
            aie::accum<accfloat, 64> a;
            a.from_vector(aie::load_v<64>(y_acc + 64 * rt));
            aie::store_v(y + 64 * rt, a.template to_vector<bf16>());
        }
        _lock_release(y_cons_lock);
    }
    _lock_release(x_prod_lock);
}
}
