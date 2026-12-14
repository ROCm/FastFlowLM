// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

// Glue passes of the fused Parakeet block (modes >= 16 of gemm_body). A core (r, c) works on its 128 columns
// (512 j + 64 c + [0, 64), j = 0, 1) of row group r. Inputs come over the weight stream as slab chunks
// [r 4][16 rows][64] bf16; outputs leave over the y channel (host/glue_seq.hpp places them).
#pragma once
#include "aie_kernel_utils.h"

namespace glue {

constexpr int MODE_LN = 16, MODE_CONV = 17, MODE_ATT = 18;
using v32f = aie::vector<float, 32>;
using v32b = aie::vector<bfloat16, 32>;
using a32 = aie::accum<accfloat, 32>;

struct io_t {
    float *acc;
    uint8 *x0, *x1, *w0, *w1, *scratch;
    float *f1, *f2;
    int r;
};

static inline __attribute__((always_inline)) a32 af(const v32b &v) {
    a32 a;
    a.from_vector(v);
    return a;
}
static inline __attribute__((always_inline)) a32 af(const v32f &v) {
    a32 a;
    a.from_vector(v);
    return a;
}

static inline const uint8 *w_take(const io_t &io) {
    _lock_acquire(W_CONS);
    const uint8 *p = w_pong ? io.w1 : io.w0;
    w_pong = !w_pong;
    return p;
}
static inline void w_give() { _lock_release(W_PROD); }
static inline const uint8 *x_take(const io_t &io) {
    _lock_acquire(X_CONS);
    const uint8 *p = x_pong ? io.x1 : io.x0;
    x_pong = !x_pong;
    return p;
}
static inline void x_give() { _lock_release(X_PROD); }
static inline float *y_take(const io_t &io) {
    _lock_acquire(Y_PROD);
    float *s = io.acc + SLOT_FLOATS * y_slot;
    y_slot = y_slot + 1 == MAX_STRIPS ? 0 : y_slot + 1;
    return s;
}
static inline void y_give() { _lock_release(Y_CONS); }

// the upper 2 KB of accumulator slot u (the y channel only sends the lower 2 KB)
static inline bfloat16 *upper(const io_t &io, int u) { return (bfloat16 *)(io.acc + SLOT_FLOATS * u + 512); }

// bf16 [16][64] row-major -> a y unit that lands as 16 rows of 64 (four 16 x 16 blocks at 512 B steps, see epilogue_bf16)
__attribute__((noinline)) void send_bf16(const io_t &io, const bfloat16 *m) {
    bfloat16 *d = (bfloat16 *)y_take(io);
    #pragma clang loop unroll(disable) pipeline(disable)
    for (int a = 0; a < 16; a++)
        #pragma clang loop unroll(disable) pipeline(disable)
        for (int b = 0; b < 4; b++) aie::store_v(d + 256 * b + 16 * a, aie::load_v<16>(m + 64 * a + 16 * b));
    y_give();
}

// n32 x 32 bit words, linear in the unit (output word o <- slot word 8 (o / 32) + 128 ((o / 8) % 4) + o % 8)
__attribute__((noinline)) void send_words(const io_t &io, const int32 *src, int n32) {
    int32 *d = (int32 *)y_take(io);
    #pragma clang loop unroll(disable) pipeline(disable)
    for (int o = 0; o < n32; o += 8) aie::store_v(d + 8 * (o / 32) + 128 * ((o / 8) % 4), aie::load_v<8>(src + o));
    y_give();
}

// bf16 [16][64] row-major -> bfp16 half strip [8 k tiles][2 row halves][8 rows][9 B] (the next product's x), one y unit
__attribute__((noinline)) void send_bfp16(const io_t &io, const bfloat16 *m) {
    aie::block_vector_output_buffer_stream<bfp16ebs8, 64> xo((bfp16ebs8 *)io.scratch);
    #pragma clang loop unroll(disable) pipeline(disable)
    for (int kt = 0; kt < 8; kt++)
        #pragma clang loop unroll(disable) pipeline(disable)
        for (int h = 0; h < 2; h++) {
            const bfloat16 *p = m + 64 * 8 * h + 8 * kt;
            const aie::vector<bfloat16, 64> t =
                aie::concat(aie::load_v<8>(p), aie::load_v<8>(p + 64), aie::load_v<8>(p + 128), aie::load_v<8>(p + 192),
                            aie::load_v<8>(p + 256), aie::load_v<8>(p + 320), aie::load_v<8>(p + 384), aie::load_v<8>(p + 448));
            aie::accum<accfloat, 64> a;
            a.from_vector(t);
            xo << a.template to_vector<bfp16ebs8>();
        }
    send_words(io, (const int32 *)io.scratch, 288);
}

// ---- LayerNorm pass (array helpers keep the vectors in memory: small code, no spills around calls)

// dst = a * b over n floats (fp32, all 24 bits); b is a scalar (b[0]) when bs == 0
__attribute__((noinline)) void vmul(float *dst, const float *a, const float *b, int n, int bs) {
    const v32f b0 = aie::broadcast<float, 32>(b[0]);
#pragma clang loop unroll(disable) pipeline(disable)
    for (int i = 0; i < n; i += 32) aie::store_v(dst + i, aie::mul(aie::load_v<32>(a + i), bs ? aie::load_v<32>(b + i) : b0).template to_vector<float>());
}
// dst = a + b (sa 1), a - b (sa -1) or a (sa 0) over n floats
__attribute__((noinline)) void vadd(float *dst, const float *a, const float *b, int n, int sa) {
#pragma clang loop unroll(disable) pipeline(disable)
    for (int i = 0; i < n; i += 32) {
        const v32f x = aie::load_v<32>(a + i), y = aie::load_v<32>(b + i);
        aie::store_v(dst + i, sa > 0 ? aie::add(x, y) : sa < 0 ? aie::sub(x, y) : x);
    }
}

// per row of a 16 x 64 block: row mean and sum of squared deviations from it (fp32)
__attribute__((noinline)) void block_stats(const bfloat16 *m, float *mean, float *m2) {
    const bfloat16 k64 = 1.f / 64.f;
#pragma clang loop unroll(disable) pipeline(disable)
    for (int a = 0; a < 16; a++) {
        const v32b x0 = aie::load_v<32>(m + 64 * a), x1 = aie::load_v<32>(m + 64 * a + 32);
        const float mu = aie::reduce_add(aie::mac(aie::mul(x0, k64), x1, k64).template to_vector<float>());
        aie::accum<accfloat, 32> q = aie::zeros<accfloat, 32>();
#pragma clang loop unroll(disable) pipeline(disable)
        for (int h = 0; h < 2; h++) {
            const v32f d = aie::sub(af(aie::load_v<32>(m + 64 * a + 32 * h)).template to_vector<float>(), mu);
            q = aie::add(q, aie::mul(d, d));
        }
        mean[a] = mu;
        m2[a] = aie::reduce_add(q.template to_vector<float>());
    }
}

// f2 layout (floats): stats arrays of 64 rows
constexpr int F_BM = 0, F_BQ = 128, F_UNIT = 256, F_T = 384, F_T2 = 448, F_SM = 512, F_SQ = 576, F_MEAN = 640, F_RSTD = 704,
              F_ALL = 768, F_A = 1280, F_C = 1408;

// stats of the group's rows (2 ns blocks in the upper slot halves) -> y unit [mean 64][m2 64] (rows 0..47 used); the 8
// units of core row r come back over the x stream -> mean, rstd (Chan's merge over 8 x 128 columns)
__attribute__((noinline)) void ln_stats(const io_t &io, int ns) {
    float *f = io.f2;
    const float c_half = 0.5f, c32 = 32.f, c8 = 0.125f, c128 = 128.f, c1024 = 1.f / 1024.f;
#pragma clang loop unroll(disable) pipeline(disable)
    for (int b = 0; b < 2 * ns; b++) block_stats(upper(io, b), f + F_BM + 64 * (b & 1) + 16 * (b >> 1), f + F_BQ + 64 * (b & 1) + 16 * (b >> 1));
    // merge j 0 / j 1 (64 columns each): mean = (m0 + m1) / 2, m2 = q0 + q1 + 32 (m1 - m0)^2
    vadd(f + F_T, f + F_BM + 64, f + F_BM, 64, -1);
    vmul(f + F_T, f + F_T, f + F_T, 64, 1);
    vmul(f + F_T, f + F_T, &c32, 64, 0);
    vadd(f + F_UNIT + 64, f + F_BQ, f + F_BQ + 64, 64, 1);
    vadd(f + F_UNIT + 64, f + F_UNIT + 64, f + F_T, 64, 1);
    vadd(f + F_UNIT, f + F_BM, f + F_BM + 64, 64, 1);
    vmul(f + F_UNIT, f + F_UNIT, &c_half, 64, 0);
    send_words(io, (const int32 *)(f + F_UNIT), 128);
    // the 8 units of core row r: mean = sum m_k / 8, m2 = sum q_k + 128 sum (m_k - mean)^2
#pragma clang loop unroll(disable) pipeline(disable)
    for (int k = 0; k < 8; k++) {
        const float *u = (const float *)x_take(io);
        vadd(f + F_ALL + 64 * k, u, u, 64, 0);
        vadd(f + F_SQ, k ? f + F_SQ : u + 64, u + 64, 64, k ? 1 : 0);
        x_give();
    }
    vadd(f + F_SM, f + F_ALL, f + F_ALL + 64, 64, 1);
#pragma clang loop unroll(disable) pipeline(disable)
    for (int k = 2; k < 8; k++) vadd(f + F_SM, f + F_SM, f + F_ALL + 64 * k, 64, 1);
    vmul(f + F_MEAN, f + F_SM, &c8, 64, 0);
#pragma clang loop unroll(disable) pipeline(disable)
    for (int k = 0; k < 8; k++) {
        vadd(f + F_T, f + F_ALL + 64 * k, f + F_MEAN, 64, -1);
        vmul(f + F_T, f + F_T, f + F_T, 64, 1);
        vmul(f + F_T, f + F_T, &c128, 64, 0);
        vadd(f + F_SQ, f + F_SQ, f + F_T, 64, 1);
    }
    // var + eps = m2 / 1024 + 1e-5; rstd = 1 / sqrt: bit guess + 3 Newton steps y (1.5 - 0.5 v y^2)
    vmul(f + F_T, f + F_SQ, &c1024, 64, 0);
    {
        const v32f eps = aie::broadcast<float, 32>(1e-5f), magic = aie::vector_cast<float>(aie::broadcast<int32, 32>(0x5F3759DF));
#pragma clang loop unroll(disable) pipeline(disable)
        for (int i = 0; i < 64; i += 32) {
            const v32f v = aie::add(aie::load_v<32>(f + F_T + i), eps);
            aie::store_v(f + F_T + i, aie::mul(v, c_half).template to_vector<float>());
            aie::store_v(f + F_RSTD + i, aie::vector_cast<float>(aie::sub(aie::vector_cast<int32>(magic), aie::downshift(aie::vector_cast<int32>(v), 1))));
        }
    }
#pragma clang loop unroll(disable) pipeline(disable)
    for (int it = 0; it < 3; it++) {
        vmul(f + F_T2, f + F_RSTD, f + F_RSTD, 64, 1);
        vmul(f + F_T2, f + F_T2, f + F_T, 64, 1);
#pragma clang loop unroll(disable) pipeline(disable)
        for (int i = 0; i < 64; i += 32) aie::store_v(f + F_T2 + i, aie::sub(aie::broadcast<float, 32>(1.5f), aie::load_v<32>(f + F_T2 + i)));
        vmul(f + F_RSTD, f + F_RSTD, f + F_T2, 64, 1);
    }
}

// in place: y = rbf(x A + C), A = rstd gamma, C = beta - mean A (per row, fp32), x A as three exact bf16 products
__attribute__((noinline)) void ln_apply(const io_t &io, int ns, const float *gamma, const float *beta) {
    float *f = io.f2, *A = f + F_A, *C = f + F_C;
#pragma clang loop unroll(disable) pipeline(disable)
    for (int row = 0; row < 16 * ns; row++) {
        vmul(A, gamma, f + F_RSTD + row, 128, 0);
        vmul(C, A, f + F_MEAN + row, 128, 0);
        vadd(C, beta, C, 128, -1);
#pragma clang loop unroll(disable) pipeline(disable)
        for (int j = 0; j < 2; j++) {
            bfloat16 *p = upper(io, 2 * (row >> 4) + j) + 64 * (row & 15);
#pragma clang loop unroll(disable) pipeline(disable)
            for (int h = 0; h < 64; h += 32) {
                const v32f a = aie::load_v<32>(A + 64 * j + h);
                const v32b ah = af(a).template to_vector<bfloat16>();
                const v32f r1 = aie::sub(a, af(ah).template to_vector<float>());
                const v32b am = af(r1).template to_vector<bfloat16>();
                const v32b al = af(aie::sub(r1, af(am).template to_vector<float>())).template to_vector<bfloat16>();
                const v32b x = aie::load_v<32>(p + h);
                a32 acc = af(aie::load_v<32>(C + 64 * j + h));
                acc = aie::mac(aie::mac(aie::mac(acc, x, ah), x, am), x, al);
                aie::store_v(p + h, acc.template to_vector<bfloat16>());
            }
        }
    }
}

// RTP [4] flags: 1 residual add (R + scale Y), 2 two LayerNorms (the second's input is the first's output, which is
// also the residual stream sent out); [5] scale (bf16 bits); [7] strips per group (<= 3: the upper slot halves hold 2 x 3).
// Weight stream: a params pair (even: gamma1, beta1, gamma2, beta2 fp32 [128] each; odd: unused), then per strip s and
// j: the R chunk and (residual) the Y chunk. y units per group of <= 3 strips: [R units (2 ns), one-LN residual pass
// only] [stats] ([R units] [stats], two LNs) [bfp16 half strips (2 ns)].
__attribute__((noinline)) void ln_pass(const io_t &io, int S, int flags, int scale_bits, int gs) {
    float *par = io.f1;
    {
        const float *p = (const float *)w_take(io);
        #pragma clang loop unroll(disable) pipeline(disable)
        for (int i = 0; i < 512; i += 32) aie::store_v(par + i, aie::load_v<32>(p + i));
        w_give();
        w_take(io);
        w_give();
    }
    const bool res = flags & 1, two = flags & 2;
    const v32b sc = aie::broadcast<bfloat16, 32>(aie::vector_cast<bfloat16>(aie::broadcast<int16, 32>((int16)scale_bits))[0]);
    #pragma clang loop unroll(disable) pipeline(disable)
    for (int s0 = 0; s0 < S; s0 += gs) {
        const int ns = S - s0 < gs ? S - s0 : gs;
        #pragma clang loop unroll(disable) pipeline(disable)
        for (int b = 0; b < 2 * ns; b++) {
            const bfloat16 *R = (const bfloat16 *)w_take(io) + 1024 * io.r;
            bfloat16 *u = upper(io, b);
            if (res) {
                const bfloat16 *Y = (const bfloat16 *)w_take(io) + 1024 * io.r;
                #pragma clang loop unroll(disable) pipeline(disable)
                for (int i = 0; i < 1024; i += 32)
                    aie::store_v(u + i, aie::mac(af(aie::load_v<32>(R + i)), aie::load_v<32>(Y + i), sc).template to_vector<bfloat16>());
                w_give();
            } else {
                #pragma clang loop unroll(disable) pipeline(disable)
                for (int i = 0; i < 1024; i += 32) aie::store_v(u + i, aie::load_v<32>(R + i));
            }
            w_give();
            if (res && !two) send_bf16(io, u);
        }
        ln_stats(io, ns);
        if (two) {
            ln_apply(io, ns, par, par + 128);
            #pragma clang loop unroll(disable) pipeline(disable)
            for (int b = 0; b < 2 * ns; b++) send_bf16(io, upper(io, b));
            ln_stats(io, ns);
        }
        ln_apply(io, ns, two ? par + 256 : par, two ? par + 384 : par + 128);
        #pragma clang loop unroll(disable) pipeline(disable)
        for (int b = 0; b < 2 * ns; b++) send_bfp16(io, upper(io, b));
    }
}


// ---- conv module pass: GLU, depthwise conv 9 ('same', zero padding), BatchNorm (folded into the taps), SiLU

// f2 layout (floats) of the conv pass: taps (BN scale folded in) as bf16 splits [9][3][64] (hi, mid, lo: the fp32 tap
// exactly), BN shift [64] (params of one j), halo rows bf16 [8][64] (4 before the row group, 4 after), GLU multiplier [512]
constexpr int C_SHIFT = 864, C_PARAMS = 928, C_HALO = 928, C_M = 1184;

__attribute__((noinline)) void to_f32(float *dst, const bfloat16 *src, int n) {
#pragma clang loop unroll(disable) pipeline(disable)
    for (int i = 0; i < n; i += 32) aie::store_v(dst + i, af(aie::load_v<32>(src + i)).template to_vector<float>());
}
__attribute__((noinline)) void to_bf16(bfloat16 *dst, const float *src, int n) {
#pragma clang loop unroll(disable) pipeline(disable)
    for (int i = 0; i < n; i += 32) aie::store_v(dst + i, af(aie::load_v<32>(src + i)).template to_vector<bfloat16>());
}

// rows [0, rows) of dst = bf16(a sigmoid(g)) for rows < valid, zero after (64 channels per row; rows 4 or 16)
__attribute__((noinline)) void glu(const io_t &io, const bfloat16 *a, const bfloat16 *g, bfloat16 *dst, int rows, int valid) {
    float *h = io.f1, *m = io.f2 + C_M;
    const int v = valid < 0 ? 0 : valid > rows ? rows : valid;
#pragma clang loop unroll(disable) pipeline(disable)
    for (int p = 0; p < 64 * v; p += 512) {
        const int np = 64 * v - p < 512 ? 64 * v - p : 512;
        to_f32(h, g + p, np);
        to_f32(m, a + p, np);
        silu::sigmul(h, h, m, np);
        to_bf16(dst + p, h, np);
    }
#pragma clang loop unroll(disable) pipeline(disable)
    for (int i = 64 * v; i < 64 * rows; i += 32) aie::store_v(dst + i, aie::zeros<bfloat16, 32>());
}

// RTP [3] S (real strips), [4] T (rows of the chunk). Weight stream per j: params (even) + any (odd), then per strip s
// the GLU input chunks a (even) and gate (odd) of (s, j). y units: per j, per strip, the bfp16 half strip of the
// conv module's inner output (the pw2 product's x).
__attribute__((noinline)) void conv_pass(const io_t &io, int S, int T) {
    float *f = io.f2, *tmp = io.f1;
    bfloat16 *halo = (bfloat16 *)(f + C_HALO), *out = (bfloat16 *)io.x0;
    const int r = io.r, nv = T - 16 * S * r;
    const bfloat16 *rows[24];
#pragma clang loop unroll(disable) pipeline(disable)
    for (int j = 0; j < 2; j++) {
        vadd(f, (const float *)w_take(io), f, C_PARAMS, 0);
        w_give();
        w_take(io);
        w_give();
#pragma clang loop unroll(disable) pipeline(disable)
        for (int s = 0; s < S; s++) {
            const bfloat16 *A = (const bfloat16 *)w_take(io), *Gt = (const bfloat16 *)w_take(io);
            glu(io, A + 1024 * r, Gt + 1024 * r, upper(io, s), 16, nv - 16 * s);
            if (s == S - 1) glu(io, A + 1024 * (r - 1) + 768, Gt + 1024 * (r - 1) + 768, halo, 4, r > 0 ? 4 : 0);
            if (s == 0) glu(io, A + 1024 * (r + 1), Gt + 1024 * (r + 1), halo + 256, 4, r < 3 ? nv - 16 * S : 0);
            w_give();
            w_give();
        }
#pragma clang loop unroll(disable) pipeline(disable)
        for (int s = 0; s < S; s++) {
#pragma clang loop unroll(disable) pipeline(disable)
            for (int i = 0; i < 24; i++) {
                const int t = 16 * s - 4 + i;
                rows[i] = t < 0 ? halo + 64 * (t + 4) : t >= 16 * S ? halo + 64 * (t - 16 * S + 4) : upper(io, t >> 4) + 64 * (t & 15);
            }
#pragma clang loop unroll(disable) pipeline(disable)
            for (int hb = 0; hb < 2; hb++) {
#pragma clang loop unroll(disable) pipeline(disable)
                for (int i = 0; i < 8; i++)
#pragma clang loop unroll(disable) pipeline(disable)
                    for (int cg = 0; cg < 64; cg += 32) {
                        a32 acc = af(aie::load_v<32>(f + C_SHIFT + cg));
#pragma clang loop unroll(disable) pipeline(disable)
                        for (int k = 0; k < 9; k++) {
                            const v32b x = aie::load_v<32>(rows[8 * hb + i + k] + cg);
                            const bfloat16 *w = (const bfloat16 *)f + 192 * k + cg;
                            acc = aie::mac(aie::mac(aie::mac(acc, x, aie::load_v<32>(w)), x, aie::load_v<32>(w + 64)), x, aie::load_v<32>(w + 128));
                        }
                        aie::store_v(tmp + 64 * i + cg, acc.template to_vector<float>());
                    }
                silu::sigmul(tmp, tmp, tmp, 512);
                to_bf16(out + 512 * hb, tmp, 512);
            }
            send_bfp16(io, out);
        }
    }
}

}  // namespace glue
