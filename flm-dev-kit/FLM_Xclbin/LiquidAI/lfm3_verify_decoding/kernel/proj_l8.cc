// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.

#include <aie_api/aie.hpp>

#include "aie_kernel_utils.h"
#include "common.h"

constexpr int LT = 8;
constexpr int Q4NX_ROW_BLOCK_SIZE = 32;
constexpr int Q4NX_COL_BLOCK_SIZE = 256;
constexpr int Q4NX_GROUP_SIZE = 32;
constexpr int x_prod_lock = 0, x_cons_lock = 1;
constexpr int w_prod_lock = 2, w_cons_lock = 3;
constexpr int y_prod_lock = 4, y_cons_lock = 5, rtp_lock = 6;

// The base LFM3 Q4_0 block retains the empty Q4_1 minimum plane in its device BO.
typedef struct {
    bf16 scales[Q4NX_ROW_BLOCK_SIZE * Q4NX_COL_BLOCK_SIZE / Q4NX_GROUP_SIZE];
    bf16 mins[Q4NX_ROW_BLOCK_SIZE * Q4NX_COL_BLOCK_SIZE / Q4NX_GROUP_SIZE];
    int4 qs[Q4NX_ROW_BLOCK_SIZE * Q4NX_COL_BLOCK_SIZE];
} q40_block_t;

// accumulators [sl 0..4)[t 0..8)[n 0..8) f32, sl = rh*2+nh  <=> rows sl*8 .. sl*8+7 of the 32-row block
alignas(aie::vector_decl_align) static float g_acc[LT * Q4NX_ROW_BLOCK_SIZE] AIE_PERSIST_ZERO;

static aie::vector<bf16, 64> repeat_scale(const aie::vector<bf16, 8>& scale) {
    const auto pair = aie::concat(scale, scale);
    const auto quad = aie::concat(pair, pair);
    return aie::concat(quad, quad);
}

// x is [32 groups][8 token rows][8 input values]. Stream each 32 x 256 block of weights once.
static void q4_block_l8(const q40_block_t* w, const bf16* x) {
    const int4* qs_ptr = w->qs;
    for (int rh = 0; rh < 2; rh++) {
        float* dst = g_acc + rh * 128;
        aie::accum<accfloat, 64> a(aie::load_v<64>(dst));
        aie::accum<accfloat, 64> b(aie::load_v<64>(dst + 64));
        for (int s = 0; s < 8; s++) {
            aie::mmul<8, 8, 8, bf16, bf16, accfloat> left, right;
            AIE_LOOP_UNROLL_FULL
            for (int j = 0; j < 4; j++) {
                aie::vector<int4, 128> q = aie::load_v<128>(qs_ptr);
                qs_ptr += 64;
                const auto bv = aie::to_float<bf16>(q);
                const auto B0 = aie::filter_even(bv, 8);
                const auto B1 = aie::filter_odd(bv, 8);
                aie::vector<bf16, 64> A = aie::load_v<64>(x + (s * 4 + j) * 64);
                if (j == 0) {
                    left.mul(A, B0);
                    right.mul(A, B1);
                } else {
                    left.mac(A, B0);
                    right.mac(A, B1);
                }
            }
            // Match layer.xclbin: round each 32-column dot product to BF16 before scaling.
            const auto scale = aie::load_v<16>(w->scales + s * 32 + rh * 16);
            a = aie::mac(a, left.template to_vector<bf16>(), repeat_scale(scale.extract<8>(0)));
            b = aie::mac(b, right.template to_vector<bf16>(), repeat_scale(scale.extract<8>(1)));
        }
        aie::store_v(dst, a.template to_vector<float>());
        aie::store_v(dst + 64, b.template to_vector<float>());
    }
}

extern "C" void proj_l8(bf16* y0, bf16* y1, q40_block_t* w0, q40_block_t* w1,
                        bf16* x0, bf16* x1, int32_t* shape) {
    static bool x_ping AIE_PERSIST_ZERO = false;
    static bool w_ping AIE_PERSIST_ZERO = false;
    static bool y_ping AIE_PERSIST_ZERO = false;
    _lock_acquire(rtp_lock);
    const int blocks = shape[0], rounds = shape[1];
    for (int r = 0; r < rounds; ++r) {
        AIE_LOOP_UNROLL_FULL
        for (int j = 0; j < LT * Q4NX_ROW_BLOCK_SIZE; j += 16)
            aie::store_v(g_acc + j, aie::zeros<float, 16>());
        for (int k = 0; k < blocks; ++k) {
            _lock_acquire(x_cons_lock);
            _lock_acquire(w_cons_lock);
            q4_block_l8(w_ping ? w1 : w0, x_ping ? x1 : x0);
            w_ping = !w_ping;
            x_ping = !x_ping;
            _lock_release(w_prod_lock);
            _lock_release(x_prod_lock);
        }
        _lock_acquire(y_prod_lock);
        bf16* y = y_ping ? y1 : y0;
        y_ping = !y_ping;
        AIE_LOOP_UNROLL_FULL
        for (int sl = 0; sl < 4; ++sl) {
            aie::accum<accfloat, 64> a;
            a.from_vector(aie::load_v<64>(g_acc + sl * 64));
            const auto v = a.template to_vector<bf16>();
            AIE_LOOP_UNROLL_FULL
            for (int t = 0; t < LT; ++t)
                aie::store_v(y + t * Q4NX_ROW_BLOCK_SIZE + sl * 8, v.extract<8>(t));
        }
        _lock_release(y_cons_lock);
    }
}
