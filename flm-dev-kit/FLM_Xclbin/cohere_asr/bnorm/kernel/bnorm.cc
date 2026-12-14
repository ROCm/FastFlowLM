// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

// Cohere Transcribe 2 Nano's boundary head, a block's elementwise part on one core: x' = rbf(a + b) over F frames of 256
// channels, then GroupNorm with one group over all of them, as the engine's host code (torch.masked's bf16 mean and
// biased variance):
//   mean = rbf(rbf(sum x') / count), d = rbf(x' - mean), var = rbf(rbf(sum rbf(d d)) / count),
//   den = rbf(sqrt(rbf(var + eps))), xn = rbf(rbf(rbf(d / den) w) + b)
// Every column's core reads all F frames twice (pass 1: the sum, pass 2: the squares; they all get the same statistics),
// then writes x' and xn of its segment (pass 3). Rows past F in a block are read and ignored, written as zeros.
// RTP: [0] F, [1] t0 (the segment's first frame), [2] segment blocks SB, [3] blocks of all frames FB, [4] eps (float
// bits), [5] 1 / count (float bits), [6] Z: blocks of zeros to write to xn after the segment (the next product's padding).
// Stream b starts with a block holding the norm weight and bias.

#include <aie_api/aie.hpp>
#include "aie_kernel_utils.h"
#include "typedef.hpp"

// lock ids, as iron/bnorm_tile.py
constexpr int a_prod_lock = 0, a_cons_lock = 1;
constexpr int b_prod_lock = 2, b_cons_lock = 3;
constexpr int x_prod_lock = 4, x_cons_lock = 5;
constexpr int n_prod_lock = 6, n_cons_lock = 7;
constexpr int rtp_sync_lock = 8;   // set by the host once this call's RTPs are written

constexpr int C = 256, BLK = 8, VEC = 32;

namespace {
/// round to the nearest even bf16, as a float
inline float rbf_s(float x) {
    unsigned u;
    __builtin_memcpy(&u, &x, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    u &= 0xFFFF0000u;
    float r;
    __builtin_memcpy(&r, &u, 4);
    return r;
}

/// 1 / sqrt(v): the hardware invsqrt and two Newton steps
inline float rsqrt_f32(float v) {
    float r = aie::invsqrt(v);
    r = r * (1.5f - 0.5f * v * r * r);
    return r * (1.5f - 0.5f * v * r * r);
}

/// r as three bf16 parts, so that x r is three exact native products
struct split3 {
    bf16 a, b, c;
    explicit split3(float r) {
        a = (bf16)r;
        const float e = r - (float)a;
        b = (bf16)e;
        c = (bf16)(e - (float)b);
    }
};

/// x' = rbf(a + b) for one frame into x
inline void add_row(bf16 *__restrict x, const bf16 *__restrict a, const bf16 *__restrict b, aie::vector<bf16, VEC> one) {
    for (int i = 0; i < C / VEC; i++) {
        aie::accum<accfloat, VEC> acc;
        acc.from_vector(aie::load_v<VEC>(a + i * VEC));
        acc = aie::mac(acc, aie::load_v<VEC>(b + i * VEC), one);
        aie::store_v(x + i * VEC, acc.template to_vector<bf16>());
    }
}
}  // namespace

extern "C" {
    void bnorm(
        bf16 *__restrict a_ping, bf16 *__restrict a_pong,
        bf16 *__restrict b_ping, bf16 *__restrict b_pong,
        bf16 *__restrict x_ping, bf16 *__restrict x_pong,
        bf16 *__restrict n_ping, bf16 *__restrict n_pong,
        bf16 *__restrict params,
        int * rtp
    ){
        // Peano's loader does not zero .bss: the ping / pong selectors live in .data
        AIE_PERSIST_ZERO static bool is_a_ping = false;
        AIE_PERSIST_ZERO static bool is_b_ping = false;
        AIE_PERSIST_ZERO static bool is_x_ping = false;
        AIE_PERSIST_ZERO static bool is_n_ping = false;

        aie::set_rounding(aie::rounding_mode::conv_even);

        _lock_acquire(rtp_sync_lock);
        const int F = rtp[0], t0 = rtp[1], SB = rtp[2], FB = rtp[3];
        const float eps = *(const float*)(rtp + 4), inv_count = *(const float*)(rtp + 5);
        const int Z = rtp[6];

        auto a_take = [&]() -> const bf16* {
            _lock_acquire(a_cons_lock);
            is_a_ping = !is_a_ping;
            return is_a_ping ? a_ping : a_pong;
        };
        auto b_take = [&]() -> const bf16* {
            _lock_acquire(b_cons_lock);
            is_b_ping = !is_b_ping;
            return is_b_ping ? b_ping : b_pong;
        };
        const aie::vector<bf16, VEC> one = aie::broadcast<bf16, VEC>((bf16)1.0f);

        {   // the parameter block: norm weight [256], bias [256]
            const bf16* p = b_take();
            for (int i = 0; i < 2 * C / VEC; i++) aie::store_v(params + i * VEC, aie::load_v<VEC>(p + i * VEC));
            _lock_release(b_prod_lock);
        }

        alignas(64) bf16 xr[C];
        // pass 1: sum x'
        aie::accum<accfloat, VEC> s = aie::zeros<accfloat, VEC>();
        for (int blk = 0; blk < FB; blk++) {
            const bf16* a = a_take();
            const bf16* b = b_take();
            const int rows = F - blk * BLK < BLK ? F - blk * BLK : BLK;
            for (int r = 0; r < rows; r++) {
                add_row(xr, a + r * C, b + r * C, one);
                for (int i = 0; i < C / VEC; i++) s = aie::mac(s, aie::load_v<VEC>(xr + i * VEC), one);
            }
            _lock_release(a_prod_lock);
            _lock_release(b_prod_lock);
        }
        const float mean = rbf_s(rbf_s(aie::reduce_add(s.template to_vector<float>())) * inv_count);
        const aie::vector<bf16, VEC> neg_mean = aie::broadcast<bf16, VEC>((bf16)(-mean));

        // pass 2: sum rbf(d d)
        aie::accum<accfloat, VEC> q = aie::zeros<accfloat, VEC>();
        for (int blk = 0; blk < FB; blk++) {
            const bf16* a = a_take();
            const bf16* b = b_take();
            const int rows = F - blk * BLK < BLK ? F - blk * BLK : BLK;
            for (int r = 0; r < rows; r++) {
                add_row(xr, a + r * C, b + r * C, one);
                for (int i = 0; i < C / VEC; i++) {
                    aie::accum<accfloat, VEC> d;
                    d.from_vector(aie::load_v<VEC>(xr + i * VEC));
                    d = aie::mac(d, neg_mean, one);
                    const aie::vector<bf16, VEC> dv = d.template to_vector<bf16>();
                    const aie::vector<bf16, VEC> sq = aie::mul(dv, dv).template to_vector<bf16>();
                    q = aie::mac(q, sq, one);
                }
            }
            _lock_release(a_prod_lock);
            _lock_release(b_prod_lock);
        }
        const float var = rbf_s(rbf_s(aie::reduce_add(q.template to_vector<float>())) * inv_count);
        const float v = rbf_s(var + eps);
        const float den = rbf_s(v * rsqrt_f32(v));
        float inv = rsqrt_f32(den);
        inv = inv * inv;
        inv = inv * (2.0f - den * inv);   // a Newton step of 1 / den
        const split3 p(inv);

        // pass 3: this column's segment, x' and xn
        for (int blk = 0; blk < SB; blk++) {
            const bf16* a = a_take();
            const bf16* b = b_take();
            _lock_acquire(x_prod_lock);
            is_x_ping = !is_x_ping;
            bf16* xo = is_x_ping ? x_ping : x_pong;
            _lock_acquire(n_prod_lock);
            is_n_ping = !is_n_ping;
            bf16* no = is_n_ping ? n_ping : n_pong;
            const int first = t0 + blk * BLK;
            for (int r = 0; r < BLK; r++) {
                bf16* xrow = xo + r * C;
                bf16* nrow = no + r * C;
                if (first + r >= F) {
                    for (int i = 0; i < C / VEC; i++) {
                        aie::store_v(xrow + i * VEC, aie::zeros<bf16, VEC>());
                        aie::store_v(nrow + i * VEC, aie::zeros<bf16, VEC>());
                    }
                    continue;
                }
                add_row(xrow, a + r * C, b + r * C, one);
                for (int i = 0; i < C / VEC; i++) {
                    aie::accum<accfloat, VEC> d;
                    d.from_vector(aie::load_v<VEC>(xrow + i * VEC));
                    d = aie::mac(d, neg_mean, one);
                    const aie::vector<bf16, VEC> dv = d.template to_vector<bf16>();
                    aie::accum<accfloat, VEC> t = aie::mul(dv, p.a);
                    t = aie::mac(t, dv, p.b);
                    t = aie::mac(t, dv, p.c);
                    const aie::vector<bf16, VEC> m =
                        aie::mul(t.template to_vector<bf16>(), aie::load_v<VEC>(params + i * VEC)).template to_vector<bf16>();
                    aie::accum<accfloat, VEC> o;
                    o.from_vector(m);
                    o = aie::mac(o, aie::load_v<VEC>(params + C + i * VEC), one);
                    aie::store_v(nrow + i * VEC, o.template to_vector<bf16>());
                }
            }
            _lock_release(a_prod_lock);
            _lock_release(b_prod_lock);
            _lock_release(x_cons_lock);
            _lock_release(n_cons_lock);
        }
        for (int z = 0; z < Z; z++) {
            _lock_acquire(n_prod_lock);
            is_n_ping = !is_n_ping;
            bf16* no = is_n_ping ? n_ping : n_pong;
            for (int i = 0; i < BLK * C / VEC; i++) aie::store_v(no + i * VEC, aie::zeros<bf16, VEC>());
            _lock_release(n_cons_lock);
        }
    }
}
