// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.
//
// Stream core of the Qwen4-35B-A3B verify overlay: the decode overlay's stream protocol (4736-byte units on S2MM 1,
// a task = a header unit with its x from byte X_OFF on, then its weight units; y units of 96 floats on MM2S 0), for
// 8 tokens at once. The core runs task after task and never returns.
//
// The 8 tokens' x arrives as bf16 in chunks of 64 columns ([chunk][token 8][64]) and is kept as int8 tiles
// [kt][k 8][token 8] (64 bytes each) with one scale per token and 256-column block (xs: [cb][token 8] bf16, from
// byte XS_OFF) in xt, a buffer of the neighbour tile (up to K 4096); the weights are multiplied by the 8 x 8 x 8
// integer mmul (int8 or unpacked uint4 times int8), C[row 8][token 8] per tile.
//
// Tasks:
//   OP_SINK      [1] n units follow; y = (n, the sum of their first bytes): stream tests
//   OP_PROJ8     Q8_0 half blocks (16 rows x 256 columns, q8_to_npu order): [1] groups G, [2] col blocks nc (<= 16),
//                [3] half blocks per group nb (1-6), x = 8 tokens x nc 256; per group its weights as [cb][nb] and 8 y
//                units, one per token: row 16 b + i of the group at y[16 b + i]. Word 0 | PACKED: the half blocks
//                come without their padding (4352 bytes each, back to back across units), the last unit filled up
//                to its end. p = sum q x per 32-column group (int), then acc += bf16(p) bf16(d xs).
//   OP_EXPERT8   x = 8 tokens x 2048: half `row` of one expert (Q4_K) for the 8 tokens: 8 gate_up groups (gate j,
//                up j; j = 8 row + g), h = silu(gate) up, its 256 columns written as int8 tiles (and their scales)
//                into the landing zones of both cores of the column (sc and scp), then 16 down groups of 2 blocks
//                (rows 1024 row ..) over the whole h: 6 y units per group, its acc [s 8][r 8][token 8] fp32 (row
//                32 b + 16 H + 2 r + par, s = 4 b + 2 H + par) back to back
//   OP_TOPK      (core (0, 4) only) [1] 0: a command poll of the hub's persistent protocol: the header unit's first
//                4608 bytes go to tk as they are, no y; [1] 1: the hub's address capture (args[15] = 3), its 8 words
//                come back as one y unit

#include "aie_kernel_utils.h"
#include "common.hpp"
#include "router_math.hpp"

static constexpr int UNIT = 4736;
static constexpr int RING = 4;
static constexpr int X_OFF = 128;
static constexpr int Q8_BYTES = 4352;   // a Q8_0 half block without its padding
static constexpr int PACKED = 0x100;    // header word 0: the op's Q8_0 weights come packed
static constexpr int OP_SINK = 1, OP_TOPK = 5, OP_PROJ8 = 8, OP_EXPERT8 = 10;
static constexpr int W_PROD = 0, W_CONS = 1, Y_PROD = 2, Y_CONS = 3;
static constexpr int HB_H2 = 4, HB_H3 = 5, HB_C2 = 6, HB_C3 = 7;   // the h exchange, locks of the row 3 tile
static constexpr int TK_PROD = 13, TK_CONS = 14, TK_DONE = 15;      // the command poll, locks of the hub tile
static constexpr int TILE = 72;                                     // bytes of one bfp16ebs8 8 x 8 tile (min tiles)
static constexpr int XT = 64;                                       // bytes of one int8 x tile [k 8][token 8]
static constexpr int XS_OFF = 32768;                                // xt: the scales after K 4096 of tiles

// sc: the work areas (bytes); OP_PROJ8 uses acc and stg only
static constexpr int SC_ACC = 0;        // accumulators: 6 half blocks x 128 floats, or 2 Q4_K blocks x 256 floats
static constexpr int SC_STG = 4096;     // one 256-column block of x, [chunk 4][token 8][64] bf16; later h, [g 8][256] bf16
static constexpr int SC_GS = 8192;      // group sums of x, [token 8][64 groups] fp32; later the silu scratch, 2 x 256 fp32
static constexpr int SC_B2 = 10240;     // min tiles of x, 8 column blocks
static constexpr int SC_L = 10880;      // landing zone: h of the whole expert as 64 int8 tiles (K 512), then its scales
static constexpr int SC_LGS = 15488;    // its group sums, [token 8][16 groups] fp32
static constexpr int SC_B2D = 16000;    // min tiles of h, 2 column blocks
static constexpr int SC_BYTES = 16192;

// lane r * 8 + k = v[r]
template <typename T>
static inline __attribute__((always_inline)) aie::vector<T, 64> splat8(aie::vector<T, 8> v) {
    aie::vector<T, 16> v16 = aie::concat(v, v);
    aie::vector<T, 32> v32 = aie::concat(v16, v16);
    return aie::transpose(aie::concat(v32, v32), 8, 8);
}

// lane r * 8 + k = v[k]
static inline __attribute__((always_inline)) aie::vector<bf16, 64> rep8(aie::vector<bf16, 8> v) {
    aie::vector<bf16, 16> v16 = aie::concat(v, v);
    aie::vector<bf16, 32> v32 = aie::concat(v16, v16);
    return aie::concat(v32, v32);
}

using bfp_vec = aie::block_vector<bfp16ebs8, 64>;
static inline __attribute__((always_inline)) bfp_vec to_bfp(aie::accum<accfloat, 64> a) { return a.template to_vector<bfp16ebs8>(); }
static inline __attribute__((always_inline)) bfp_vec to_bfp(aie::vector<bf16, 64> v) { return aie::accum<accfloat, 64>(v).template to_vector<bfp16ebs8>(); }

// lane r * 8 + m = xs[m] 16 (the products come shifted right by 4 bits)
static inline __attribute__((always_inline)) aie::vector<bf16, 64> x_scales16(const bf16* xs) {
    return aie::mul(rep8(aie::load_v<8>(xs)), bf16(16.0f)).to_vector<bf16>();
}

// One Q8_0 half block times the 8 tokens' int8 x of its column block (xq: 32 tiles; xr: x_scales16 of its scales),
// into acc[hp 2][row r 8][token 8] (row 8 hp + r), fp32. Per 32-column group p = q x exactly (int32, |p| < 2^19),
// then acc += bf16(p >> 4) bf16(d xs 16).
static __attribute__((noinline)) void q8_block8(float* __restrict acc, const uint8* __restrict blk, const int8* __restrict xq,
                                                aie::vector<bf16, 64> xr) {
    const bf16* d = (const bf16*)blk;
    for (int hp = 0; hp < 2; hp++) {
        const int8* q = (const int8*)(blk + 256 + 2048 * hp);
        aie::accum<accfloat, 64> c(aie::load_v<64>(acc + 64 * hp));
        for (int g = 0; g < 8; g++) {
            aie::mmul<8, 8, 8, int8, int8> p;
            p.mul(aie::load_v<64>(q + 256 * g), aie::load_v<64>(xq + 256 * g));
#pragma clang loop unroll(full)
            for (int j = 1; j < 4; j++) p.mac(aie::load_v<64>(q + 256 * g + 64 * j), aie::load_v<64>(xq + 256 * g + 64 * j));
            const aie::vector<bf16, 64> pb = aie::to_float<bf16>(p.template to_vector<int16>(4));
            const aie::vector<bf16, 64> s = aie::mul(splat8(aie::load_v<8>(d + 16 * g + 8 * hp)), xr).to_vector<bf16>();
            c = aie::mac(c, pb, s);
        }
        aie::store_v(acc + 64 * hp, c.to_vector<float>());
    }
}

// One Q4_K block (q4k_to_npu order) times the 8 tokens' int8 x of its column block (xq: 32 tiles; xs: its 8 token
// scales; b2: the min tile [token][group 8] of the group sums of the quantized x), into acc[hp 4][row r 8][token 8]
// (row 16 H + 2 r + par, hp = 2 H + par), fp32. Per 32-column group p = q x exactly (unpacked nibbles times int8);
// per hp P = sum over the groups of sc (p >> 3) in int32 (sc the group's 6-bit scale, |P| < 2^22), made fp32 by the
// magic-number add, then acc += bf16(P) bf16(d xs 8); the min term mn . the group sums is one 8 x 8 x 8 bfp product
// per hp.
static inline __attribute__((always_inline)) aie::accum<acc32, 64> q4_group(const uint8* __restrict qg, const int8* __restrict xg) {
    const aie::vector<uint8, 128> w0 = aie::unpack(aie::vector_cast<uint4>(aie::load_v<64>(qg)));
    const aie::vector<uint8, 128> w1 = aie::unpack(aie::vector_cast<uint4>(aie::load_v<64>(qg + 64)));
    aie::mmul<8, 8, 8, uint8, int8> p;
    p.mul(w0.extract<64>(0), aie::load_v<64>(xg));
    p.mac(w0.extract<64>(1), aie::load_v<64>(xg + 64));
    p.mac(w1.extract<64>(0), aie::load_v<64>(xg + 128));
    p.mac(w1.extract<64>(1), aie::load_v<64>(xg + 192));
    return p.to_accum();
}
static inline __attribute__((always_inline)) void q4_block8(float* __restrict acc, const uint8* __restrict blk, const int8* __restrict xq,
                                                           const bf16* __restrict xs, const bfp16ebs8* __restrict b2) {
    const bfp_vec bm = aie::block_vector_input_buffer_stream<bfp16ebs8, 64>(b2).pop();
    const aie::vector<bf16, 64> xr = aie::mul(rep8(aie::load_v<8>(xs)), bf16(8.0f)).to_vector<bf16>();
    for (int hp = 0; hp < 4; hp++) {
        const int H = hp >> 1, par = hp & 1;
        const uint8* q = blk + 512 + 2048 * H + 1024 * par;
        const aie::vector<int16, 64> sc = aie::vector_cast<int16>(aie::unpack(aie::load_v<64>(blk + 64 * hp)));
        aie::accum<accfloat, 64> c(aie::load_v<64>(acc + 64 * hp));
        aie::accum<accfloat, 64> t;
        t.from_vector(aie::to_float(aie::load_v<64>(blk + 256 + 64 * hp), 0));
        const aie::vector<bf16, 64> mn = aie::mul(t.to_vector<bf16>(), rep8(aie::load_v<8>((const bf16*)(blk + 4672) + 8 * hp))).to_vector<bf16>();
        c = mac_8x8_8x8T(to_bfp(aie::transpose(mn, 8, 8)), bm, c);
        aie::accum<acc32, 64> P = aie::mul(q4_group(q, xq).template to_vector<int16>(3), splat8(sc.extract<8>(0)));
#pragma clang loop unroll(full)
        for (int g = 1; g < 8; g++)
            P = aie::mac(P, q4_group(q + 128 * g, xq + 256 * g).template to_vector<int16>(3), splat8(sc.extract<8>(g)));
        const aie::vector<int32, 64> pi = aie::add(P.template to_vector<int32>(0), int32_t(0x4B400000));
        const aie::vector<float, 64> pf = aie::sub(aie::vector_cast<float>(pi), 12582912.0f);
        const aie::vector<bf16, 64> s = aie::mul(splat8(aie::load_v<8>((const bf16*)(blk + 4608) + 8 * hp)), xr).to_vector<bf16>();
        c = aie::mac(c, aie::accum<accfloat, 64>(pf).template to_vector<bf16>(), s);
        aie::store_v(acc + 64 * hp, c.to_vector<float>());
    }
}

// the sums over k of a tile sum a ([k 8][token 8] int16) per token, times the tokens' scales: 8 floats
static inline __attribute__((always_inline)) aie::vector<float, 16> tile_sums(aie::vector<int16, 64> a0, aie::vector<int16, 64> a1,
                                                                              const bf16* xs) {
    auto fold = [](aie::vector<int16, 64> a) {
        const aie::vector<int16, 32> a32 = aie::add(a.extract<32>(0), a.extract<32>(1));
        const aie::vector<int16, 16> a16 = aie::add(a32.extract<16>(0), a32.extract<16>(1));
        return aie::add(a16.extract<8>(0), a16.extract<8>(1));
    };
    const aie::vector<int16, 16> s = aie::concat(fold(a0), fold(a1));
    const aie::vector<bf16, 8> x8 = aie::load_v<8>(xs);
    return aie::mul(aie::to_float<bf16>(aie::concat(s, s)).extract<16>(0), aie::concat(x8, x8)).to_vector<float>();
}

// The per-token int8 scales of 8 absolute maxima a (16 floats, the last 8 unused): inv[m] = 126.5 / a[m] truncated
// to bf16 (x inv stays within +-127), xs[m] = 1 / inv[m]. Scalar float only through inv and bit tests (no
// soft-float multiply or compare: program memory)
static inline __attribute__((always_inline)) void token_scales(float* a, bf16* inv, bf16* xs) {
    aie::store_v(a, aie::mul(aie::load_v<16>(a), 1.0f / 126.5f).to_vector<float>());
    for (int m = 0; m < 8; m++) {
        const bool pos = __builtin_bit_cast(int32_t, a[m]) > 0;
        const uint32_t u = pos ? __builtin_bit_cast(uint32_t, aie::inv(a[m])) & 0xFFFF0000u : 0u;
        const float iv = __builtin_bit_cast(float, u);
        inv[m] = bf16(iv);
        xs[m] = bf16(pos ? aie::inv(iv) : iv);
    }
}

// bf16 tile [k][token] times the token's inv (lane k * 8 + m: inv[m]) as int8
static inline __attribute__((always_inline)) aie::vector<int8, 64> quant8(aie::vector<bf16, 64> v, aie::vector<bf16, 64> ir) {
    return aie::to_fixed<int8>(aie::mul(v, ir).to_vector<float>(), 0);
}

// lane-wise fp32 of a bf16 vector
template <int N>
static inline __attribute__((always_inline)) aie::vector<float, N> to_f32(aie::vector<bf16, N> v) {
    aie::accum<accfloat, N> a(v);
    return a.template to_vector<float>();
}

// keeps the compiler from moving buffer accesses across a lock call (the other core writes those buffers)
static inline __attribute__((always_inline)) void mem_barrier() { __builtin_aie2p_sched_barrier(); }

extern "C" __attribute__((minsize)) void decode_core(uint8* w0, uint8* w1, uint8* w2, uint8* w3, float* y0, float* y1, uint8* wrap,
                                                     uint8* sc, uint8* scp, uint8* xtb, int32_t* tk, int32_t row) {
    aie::set_rounding(aie::rounding_mode::conv_even);
    row >>= 3;   // the shim channel feeding this core is col + 8 row
    uint8* const W[RING] = {w0, w1, w2, w3};
    float* const Y[2] = {y0, y1};
    int wi = 0, yi = 0;
    auto take = [&]() -> const uint8* { _lock_acquire(W_CONS); return W[wi]; };
    auto give = [&]() { _lock_release(W_PROD); if (++wi == RING) wi = 0; };
    auto y_get = [&]() -> float* { _lock_acquire(Y_PROD); return Y[yi]; };
    auto y_put = [&]() { _lock_release(Y_CONS); yi ^= 1; };
    // the task's inputs after the header words: n bytes (multiples of 32) from X_OFF on, continuing into the
    // following units; `cur` / `off` = where the next read starts
    const uint8* cur = nullptr;
    int off = 0;
    auto read = [&](uint8* d, int n) __attribute__((noinline)) {
        while (n > 0) {
            if (off == UNIT) { give(); cur = take(); off = 0; }
            const int k = n < UNIT - off ? n : UNIT - off;
            for (int i = 0; i < k; i += 32) aie::store_v(d + i, aie::load_v<32>(cur + off + i));
            d += k;
            n -= k; off += k;
        }
    };
    int8* const xt = (int8*)xtb;
    bf16* const xts = (bf16*)(xtb + XS_OFF);
    alignas(64) float amax[16];
    alignas(32) bf16 inv[8];
    // the 8 tokens' x (ncb column blocks; [64-column chunk][token 8][64] bf16) as int8 tiles xt and their scales xts,
    // and (gs) the 32-column group sums [token][8 ncb]; then the header's last unit goes back
    auto load_x = [&](int ncb, float* gs) __attribute__((noinline)) {
        const int gpr = ncb * 8;
        uint8* const stg = sc + SC_STG;
        int8* xo = xt;
        for (int cb = 0; cb < ncb; cb++) {
            read(stg, 4096);
            const bf16* sg = (const bf16*)stg;
            for (int m = 0; m < 8; m++) {
                aie::vector<bf16, 64> mx = aie::abs(aie::load_v<64>(sg + 64 * m));
                for (int ch = 1; ch < 4; ch++) mx = aie::max(mx, aie::abs(aie::load_v<64>(sg + 512 * ch + 64 * m)));
                amax[m] = aie::reduce_max(mx);
            }
            token_scales(amax, inv, xts + 8 * cb);
            const aie::vector<bf16, 64> ir = rep8(aie::load_v<8>(inv));
            for (int ch = 0; ch < 4; ch++, sg += 512) {
                aie::vector<int16, 64> a[2] = {aie::zeros<int16, 64>(), aie::zeros<int16, 64>()};
                for (int s = 0; s < 8; s++) {
                    aie::vector<bf16, 16> v0 = aie::concat(aie::load_v<8>(sg + 8 * s), aie::load_v<8>(sg + 64 + 8 * s));
                    aie::vector<bf16, 16> v1 = aie::concat(aie::load_v<8>(sg + 128 + 8 * s), aie::load_v<8>(sg + 192 + 8 * s));
                    aie::vector<bf16, 16> v2 = aie::concat(aie::load_v<8>(sg + 256 + 8 * s), aie::load_v<8>(sg + 320 + 8 * s));
                    aie::vector<bf16, 16> v3 = aie::concat(aie::load_v<8>(sg + 384 + 8 * s), aie::load_v<8>(sg + 448 + 8 * s));
                    const aie::vector<int8, 64> qv = quant8(aie::transpose(aie::concat(aie::concat(v0, v1), aie::concat(v2, v3)), 8, 8), ir);
                    aie::store_v(xo, qv);
                    a[s >> 2] = aie::add(a[s >> 2], aie::unpack(qv));
                    xo += XT;
                }
                // the group sums of the quantized x (the min term then sees the x the q term sees)
                if (gs) {
                    alignas(64) float tmp[16];
                    aie::store_v(tmp, tile_sums(a[0], a[1], xts + 8 * cb));
                    for (int m = 0; m < 8; m++)
                        for (int hh = 0; hh < 2; hh++) gs[m * gpr + 8 * cb + 2 * ch + hh] = tmp[8 * hh + m];
                }
            }
        }
        give();
    };
    // the min tiles [token][group 8] per column block from the group sums gs [8][8 ncb]
    auto build_b2 = [&](int ncb, bfp16ebs8* b2, const float* gs) __attribute__((noinline)) {
        const int gpr = ncb * 8;
        aie::block_vector_output_buffer_stream<bfp16ebs8, 64> bo(b2);
        for (int cb = 0; cb < ncb; cb++) {
            aie::vector<float, 16> a0 = aie::concat(aie::load_v<8>(gs + 0 * gpr + 8 * cb), aie::load_v<8>(gs + 1 * gpr + 8 * cb));
            aie::vector<float, 16> a1 = aie::concat(aie::load_v<8>(gs + 2 * gpr + 8 * cb), aie::load_v<8>(gs + 3 * gpr + 8 * cb));
            aie::vector<float, 16> a2 = aie::concat(aie::load_v<8>(gs + 4 * gpr + 8 * cb), aie::load_v<8>(gs + 5 * gpr + 8 * cb));
            aie::vector<float, 16> a3 = aie::concat(aie::load_v<8>(gs + 6 * gpr + 8 * cb), aie::load_v<8>(gs + 7 * gpr + 8 * cb));
            aie::accum<accfloat, 64> a;
            a.from_vector(aie::concat(aie::concat(a0, a1), aie::concat(a2, a3)));
            bo << to_bfp(a);
        }
    };
    float* const acc = (float*)(sc + SC_ACC);
    auto zero_acc = [&](int n) { for (int i = 0; i < n; i += 64) aie::store_v(acc + i, aie::zeros<float, 64>()); };
    // one group of Q4_K weights (ncb column blocks of 2 blocks) times x tiles xq (scales xs) into acc [2][256]
    auto group4 = [&](int ncb, const int8* xq, const bf16* xs, const uint8* b2) __attribute__((noinline)) {
        zero_acc(512);
        for (int cb = 0; cb < ncb; cb++)
            for (int b = 0; b < 2; b++) {
                const uint8* blk = take();
                q4_block8(acc + 256 * b, blk, xq + 32 * XT * cb, xs + 8 * cb, (const bfp16ebs8*)(b2 + TILE * cb));
                give();
            }
    };

    for (;;) {
        cur = take();
        const volatile int* h = (const volatile int*)cur;
        const int h0 = h[0], op = h0 & 0xFF, a1 = h[1], a2 = h[2], a3 = h[3];
        const bool pk = h0 & PACKED;
        off = X_OFF;
        if (op == OP_PROJ8) {
            const int G = a1, nc = a2, nb = a3;
            load_x(nc, nullptr);
            if (pk) { cur = take(); off = 0; }
            for (int g = 0; g < G; g++) {
                zero_acc(128 * nb);
                for (int cb = 0; cb < nc; cb++) {
                    const int8* xc = xt + 32 * XT * cb;
                    const aie::vector<bf16, 64> xr = x_scales16(xts + 8 * cb);
                    for (int b = 0; b < nb; b++) {
                        // packed: the half block in place. Across two units it runs on into the next one, which
                        // follows in memory (the ring's units are back to back); after the last unit comes wrap,
                        // where the first unit's head is copied
                        const uint8* u;
                        bool st = false;
                        if (!pk) u = take();
                        else {
                            u = cur + off;
                            off += Q8_BYTES;
                            if (off > UNIT) {
                                st = true;
                                off -= UNIT;
                                _lock_acquire(W_CONS);
                                if (wi == RING - 1)
                                    for (int i = 0; i < off; i += 32) aie::store_v(wrap + i, aie::load_v<32>(W[0] + i));
                            }
                        }
                        q8_block8(acc + 128 * b, u, xc, xr);
                        if (!pk || st) give();
                        if (st) cur = W[wi];
                    }
                }
                for (int m = 0; m < 8; m++) {
                    float* y = y_get();
                    for (int b = 0; b < nb; b++)
                        for (int i = 0; i < 16; i++) y[16 * b + i] = acc[128 * b + 8 * i + m];
                    y_put();
                }
            }
            if (pk) give();
        } else if (op == OP_EXPERT8) {
            float* const gs = (float*)(sc + SC_GS);
            bfp16ebs8* const b2 = (bfp16ebs8*)(sc + SC_B2);
            float* const t = (float*)(sc + SC_GS);   // gs is spent once b2 is built
            bf16* const hst = (bf16*)(sc + SC_STG);
            uint8* const L = sc + SC_L;
            uint8* const Lp = scp + SC_L;
            float* const gsL = (float*)(sc + SC_LGS);
            float* const gsP = (float*)(scp + SC_LGS);
            load_x(8, gs);
            build_b2(8, b2, gs);
            for (int g = 0; g < 8; g++) {
                group4(8, xt, xts, (const uint8*)b2);
                // h = silu(gate) up = gate up sigmoid(gate), both blocks [hp][r][token]
                bf16* const hbf = hst + 256 * g;
                for (int k = 0; k < 256; k += 16)
                    aie::store_v(t + k, aie::mul(aie::load_v<16>(acc + k), aie::load_v<16>(acc + 256 + k)).to_vector<float>());
                router_math::sigmoid_f32<256>(t + 256, acc);
                for (int k = 0; k < 256; k += 16)
                    aie::store_v(hbf + k, aie::mul(aie::load_v<16>(t + k), aie::load_v<16>(t + 256 + k)).to_vector<bf16>());
            }
            // h's 256 columns of this core: the per-token scales
            {
                aie::vector<bf16, 64> mx = aie::abs(aie::load_v<64>(hst));
                for (int i = 1; i < 32; i++) mx = aie::max(mx, aie::abs(aie::load_v<64>(hst + 64 * i)));
                const aie::vector<bf16, 32> m32 = aie::max(mx.extract<32>(0), mx.extract<32>(1));
                const aie::vector<bf16, 16> m16 = aie::max(m32.extract<16>(0), m32.extract<16>(1));
                aie::store_v(amax, to_f32<8>(aie::max(m16.extract<8>(0), m16.extract<8>(1))));
            }
            // the peer finished reading the landing zones of the last round
            if (row == 0) _lock_acquire(HB_C3); else _down_lock_acquire(HB_C2);
            mem_barrier();
            bf16* const xsL = (bf16*)(L + 4096);
            token_scales(amax, inv, xsL + 8 * row);
            for (int m = 0; m < 8; m++) ((bf16*)(Lp + 4096))[8 * row + m] = xsL[8 * row + m];
            const aie::vector<bf16, 64> ir = rep8(aie::load_v<8>(inv));
            for (int g = 0; g < 8; g++) {
                const bf16* hbf = hst + 256 * g;
                // h columns 32 j + 16 H + 2 r + par (j = 8 row + g) as tiles kt = 4 j + tt: column 8 tt + kk is
                // H = tt >> 1, r = 4 (tt & 1) + (kk >> 1), par = kk & 1
                const uint16_t* hu = (const uint16_t*)hbf;
                int8* const xo = (int8*)L + XT * (32 * row + 4 * g);
                int8* const xp = (int8*)Lp + XT * (32 * row + 4 * g);
                aie::vector<int16, 64> a = aie::zeros<int16, 64>();
                for (int tt = 0; tt < 4; tt++) {
                    aie::vector<bf16, 64> tv;
                    const uint16_t* hb = hu + 128 * (tt >> 1) + 32 * (tt & 1);
                    for (int k = 0; k < 8; k++) tv.insert(k, aie::load_v<8>((const bf16*)(hb + 64 * (k & 1) + 8 * (k >> 1))));
                    const aie::vector<int8, 64> qv = quant8(tv, ir);
                    aie::store_v(xo + XT * tt, qv);
                    aie::store_v(xp + XT * tt, qv);
                    a = aie::add(a, aie::unpack(qv));
                }
                // its group sums per token, of the quantized h (the down projection's min term): group 8 row + g
                alignas(64) float tmp[16];
                aie::store_v(tmp, tile_sums(a, aie::zeros<int16, 64>(), xsL + 8 * row));
                const int gam = 8 * row + g;
                for (int m = 0; m < 8; m++) { gsL[m * 16 + gam] = tmp[m]; gsP[m * 16 + gam] = tmp[m]; }
            }
            mem_barrier();
            if (row == 0) { _lock_release(HB_H2); _lock_acquire(HB_H3); } else { _down_lock_release(HB_H3); _down_lock_acquire(HB_H2); }
            mem_barrier();
            bfp16ebs8* const b2d = (bfp16ebs8*)(sc + SC_B2D);
            build_b2(2, b2d, gsL);
            for (int g = 0; g < 16; g++) {
                group4(2, (const int8*)L, xsL, (const uint8*)b2d);
                // the acc as it is, [s 8][r 8][token 8] (row 32 b + 16 H + 2 r + par, s = 4 b + 2 H + par), in 6 y units
                for (int k = 0; k < 512; k += 96) {
                    float* y = y_get();
                    for (int i = 0; i < 96 && k + i < 512; i += 16) aie::store_v(y + i, aie::load_v<16>(acc + k + i));
                    y_put();
                }
            }
            mem_barrier();
            if (row == 0) _lock_release(HB_C2); else _down_lock_release(HB_C3);
        } else if (op == OP_SINK) {
            give();
            uint32_t s = 0;
            for (int i = 0; i < a1; i++) { s += *take(); give(); }
            float* y = y_get();
            ((int32_t*)y)[0] = a1;
            ((uint32_t*)y)[1] = s;
            y_put();
#ifdef HN
        } else if (op == OP_TOPK) {
            _up_lock_acquire(TK_PROD);
            mem_barrier();
            if (a1 == 0)
                for (int i = 0; i < 4608; i += 64) aie::store_v((uint8*)tk + i, aie::load_v<64>(cur + i));
            mem_barrier();
            give();
            _up_lock_release(TK_CONS);
            _up_lock_acquire(TK_DONE);
            if (a1) {   // the hub's address capture: its words at tk[256 ..] as one y unit
                mem_barrier();
                float* y = y_get();
                aie::store_v(y, aie::load_v<16>((const float*)tk + 256));
                y_put();
                mem_barrier();
            }
            _up_lock_release(TK_PROD);
#endif
        } else {
            give();
        }
    }
}
