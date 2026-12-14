// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.
//
// Stream core of the Inkling-2-Mini decode overlay. Everything arrives as a sequence of 4736-byte units (one Q4_K
// block each) on S2MM 1; a task starts with a header unit (int32 words, then the task's x at byte X_OFF), and its
// results leave as 96-float y units on MM2S 0. The core runs task after task and never returns.
//
// Tasks:
// (The verify overlay: only the ops below; the single-token ops of the decode overlay do not fit with OP_PROJ8.)
//   OP_GEMV_Q4K  [1] groups, [2] col blocks nc, x = nc * 256 bf16: y = W x for groups of 96 rows, the weights in the
//                NPU's block-triple order ([group][cb][3 row blocks], each block in q4k_to_npu order); one y unit
//                per group, row 32 b + i of the group at y[32 b + i]. fp32 accumulation of bf16 weights x bf16 x.
//   OP_EXPERT    x = 2304 bf16: one half of an expert (gate_up, situ, down), see below
//   OP_ROUTER    8 router rows (bf16 hi + lo, row-major: 2 units per row) times x hi + lo: one y unit of 8 logits
//   OP_TOPK      (core (0, 4)) the 128 logits to the hub, which routes; its ids and weights as one y unit
//   OP_PROJ      one header shared by all 16 channels: [1] nx, [2 + c] g0 | ng << 16 for channel c, [18 + m] end | xi
//                << 16 for matrix m (5 matrices; its end group, counted over all of them, and its x vector), int16
//                [46 + c] nd | xi << 8; then nx x vectors (2304 bf16 each) from X_OFF, padded to whole units. Channel
//                c runs groups g0 .. g0 + ng - 1 as OP_GEMV_Q4K (nc 9) with each group's x, then nd dense bf16 rows
//                (one unit each: 2304 bf16, then padding) times x vector xi as one more y unit (y[i] = row i); a
//                channel's groups and dense rows use at most 2 x vectors
//   OP_PROJ8     the 8-token Q4_K projection (verify): [1] ng groups, [2] ncb column blocks (K = 256 ncb), [3] reps (bench:
//                every weight block is computed reps times; 0 or 1: once); then the 8 tokens' x as 4 ncb chunks of
//                [token 8][64] bf16 from X_OFF. The channel runs ng groups of 96 rows over ncb column blocks (3 row
//                blocks each, the block-triple order of OP_GEMV_Q4K), and sends each group as 8 y units, one per token
//                (y[32 b + i] as OP_GEMV_Q4K). Weights stream once; the nibbles (q is exact) and the tokens' x are bfp16ebs8
//                (8 k per exponent), multiplied by mac_8x8_8x8T: C[row 8][token 8] per (hp, 32-column group), then
//                acc += bf16(C) S sc; the min term (M mn . the group sums of x) is one more 8 x 8 x 8 product per block
//   OP_GEMMB     8-token GEMM with bfp16ebs8 weights (the DFlash2 drafter): [1] np row-group pairs (16 rows each), [2] ncb column
//                blocks (K = 256 ncb), [3] reps (bench); then the 8 tokens' x as for OP_PROJ8. Weight unit = one 16-row x 256-column
//                slice in the layout of inkling2_bfp16.hpp ([k8 32][rows 0-7, 8-15] tiles, 4608 B, padded to the unit), units
//                [pair][column block]. Every tile is one mac_8x8_8x8T (no dequant, the block exponents are in the data); per pair
//                two y units (rows 0-7, 8-15) of [row 8][token 8] fp32 (the first 64 floats)
//   OP_GEMMX     OP_GEMMB with several x sets (the DFlash2 drafter's attention: scores K q, then V^T p): [1] np, [2] ncb, [3] nset
//                (nset ncb <= 12; nset <= 6 when ncb > 1), [4] reps (bench); the sets' x one after the other from X_OFF (each as in
//                OP_GEMMB). For every pair, every set: the two y units (rows 0-7, 8-15; [row 8][token 8]) summed over the column
//                blocks; the y units of a pair are ordered [set][half]. Each weight unit is read once and used by every set.
//   OP_ATTN      the DFlash2 drafter's attention of one kv head over a slice of its context ring, 8 query tokens x 4 query heads, in
//                one pass over the keys for the max and one for exp and P V (all products mac_8x8_8x8T, bfp16ebs8). Header words:
//                [1] nblk (blocks of 256 slots), [2] slot0 (first slot of the slice), [3] (a - 1) mod 2048, [4 + t] L_t, the number of
//                keys token t sees (key at distance d = a - pos: visible iff 1 <= d <= L_t); then Q (4 heads x 128, pre-scaled by
//                log2 e / sqrt(128)) as 8 x-chunks ([token 8][64] bf16, head-major). Weight units: K units (32 slots: 16 rows x 256
//                columns, row i of the unit's first 16 slots in columns 0-127, slot 16 + i in columns 128-255, tile order of OP_GEMMB)
//                nblk x 8, then per block b: its 8 K units and the 8 V^T units (pair q: head dim rows 16 q .., columns = the block's
//                256 slots, 8 per exponent). y: O[h][q][half] ([row 8][token 8], unnormalised: sum 2^(s - m) v) 64 units, then one unit
//                [m (h 4 x token 8) | l] with m the slice max (log2 domain) and l the sum of 2^(s - m).
//                ATTN_HD=256 (Qwen3.5-4B's drafter): 2 query heads x 256 per call (Q: the same 8 x-chunks, head-major); a K
//                unit holds 16 slots (row i = slot i, all 256 columns), so nblk x 16 K units for the max, then per block 16 K
//                units and 16 V^T units (pair q: head dim rows 16 q ..); y: O[h 2][q 16][half] 64 units, then [m | l] (h 2)
//   OP_UP        a loop controller's up projections: [1] nk controllers; the down projection's partials P[k][h][64]
//                (fp32, h: the x / message half) from X_OFF, padded to the unit; then channel c's units 9 nk c ..
//                9 nk c + 9 nk - 1, unit u = 16 rows of controller u / 144 as [64 ranks][16 forget | 16 gain] bf16
//                times g = bf16(P[k][0] + P[k][1]) (fp32 accumulation), out tanh of each; 3 units per y unit
//   op >= OP_GLUE the partner glue core runs the task (kernel/glue.hpp) on this core's ring and y buffers: the ring
//                and y indices go to rl, GL_GO starts it, GL_DONE gives the core back

#include "aie_kernel_utils.h"
#include "common.hpp"

static constexpr int UNIT = 4736;
static constexpr int RING = 4;
static constexpr int X_OFF = 128;
static constexpr int OP_GEMV_Q4K = 2, OP_EXPERT = 3, OP_ROUTER = 4, OP_TOPK = 5, OP_PROJ = 6, OP_UP = 7, OP_PROJ8 = 8, OP_GEMMB = 11, OP_GEMMX = 12, OP_ATTN = 13, OP_GLUE = 16;
// OP_ATTN head dim (128: Inkling-2-Mini, 256: Qwen3.5-4B's drafter); a call always covers 512 q columns per token
#ifndef ATTN_HD
#define ATTN_HD 128
#endif
static constexpr int AHD = ATTN_HD;
static constexpr int AH = 512 / AHD;    // q heads per call
static constexpr int AKT = AHD / 8;     // bfp16 k tiles per head
static constexpr int ASU = 4096 / AHD;  // slots per K unit (16 rows x 256 columns)
static constexpr int AKU = 256 / ASU;   // K units per block of 256 slots
static constexpr int AJ = ASU / 16;     // 16-slot halves per K unit
static constexpr int AQ = AHD / 16;     // V^T units (16 head-dim rows each) per block
static_assert(AHD == 128 || AHD == 256, "OP_ATTN: head dim 128 or 256");
static constexpr int W_PROD = 0, W_CONS = 1, Y_PROD = 2, Y_CONS = 3;
static constexpr int HB_H2 = 4, HB_H3 = 5, HB_C2 = 6, HB_C3 = 7;   // the h exchange, locks of the row 3 tile
static constexpr int GL_GO = 8, GL_DONE = 9;                       // the glue core hand-off, own locks
static constexpr int TK_PROD = 13, TK_CONS = 14, TK_DONE = 15;      // top-k with the hub, locks of the hub tile

// lane r * 8 + k = v[r]
static inline __attribute__((always_inline)) aie::vector<bf16, 64> splat8(aie::vector<bf16, 8> v) {
    aie::vector<bf16, 16> v16 = aie::concat(v, v);
    aie::vector<bf16, 32> v32 = aie::concat(v16, v16);
    return aie::transpose(aie::concat(v32, v32), 8, 8);
}

// lane r * 8 + k = v[k]
static inline __attribute__((always_inline)) aie::vector<bf16, 64> rep8(aie::vector<bf16, 8> v) {
    aie::vector<bf16, 16> v16 = aie::concat(v, v);
    aie::vector<bf16, 32> v32 = aie::concat(v16, v16);
    return aie::concat(v32, v32);
}

// lane r * 8 + k = v[k], fp32
static inline __attribute__((always_inline)) aie::vector<float, 64> rep8f(aie::vector<float, 8> v) {
    aie::vector<float, 16> v16 = aie::concat(v, v);
    aie::vector<float, 32> v32 = aie::concat(v16, v16);
    return aie::concat(v32, v32);
}

using bfp_vec = aie::block_vector<bfp16ebs8, 64>;
static inline __attribute__((always_inline)) bfp_vec to_bfp(aie::accum<accfloat, 64> a) { return a.template to_vector<bfp16ebs8>(); }
static inline __attribute__((always_inline)) bfp_vec to_bfp(aie::vector<bf16, 64> v) { return aie::accum<accfloat, 64>(v).template to_vector<bfp16ebs8>(); }

// One Q4_K block times the 8 tokens' x of its column block (xt: its 32 bfp16 tiles [kt][token][k 8]; b2: the min
// tile [token][group 8] of the group sums), into acc[hp][row r 8][token 8] fp32 (hp as in gemv_block). ss: scratch
// for the scale splats (8 x 64 bf16).
static inline void gemv_block8(float* __restrict acc, const uint8* __restrict blk, const bfp16ebs8* __restrict xt, const bfp16ebs8* __restrict b2,
                               bf16* __restrict ss) {
    const bfp_vec bm = aie::block_vector_input_buffer_stream<bfp16ebs8, 64>(b2).pop();
    for (int hp = 0; hp < 4; hp++) {
        const int H = hp >> 1, par = hp & 1;
        const uint8* q = blk + 512 + 2048 * H + 1024 * par;
        aie::accum<accfloat, 64> t;
        t.from_vector(aie::to_float(aie::load_v<64>(blk + 64 * hp), 0));
        const aie::vector<bf16, 64> a_sc = aie::mul(t.to_vector<bf16>(), rep8(aie::load_v<8>((const bf16*)(blk + 4608) + 8 * hp))).to_vector<bf16>();
        for (int g = 0; g < 8; g++) aie::store_v(ss + 64 * g, splat8(aie::shuffle_down(a_sc, 8 * g).extract<8>(0)));
        aie::accum<accfloat, 64> c(aie::load_v<64>(acc + 64 * hp));
        // min term: lane r * 8 + g = M[r] mn[r][g] (A [row][group]) times the group sums B [token][group]
        t.from_vector(aie::to_float(aie::load_v<64>(blk + 256 + 64 * hp), 0));
        const aie::vector<bf16, 64> mn = aie::mul(t.to_vector<bf16>(), rep8(aie::load_v<8>((const bf16*)(blk + 4672) + 8 * hp))).to_vector<bf16>();
        c = mac_8x8_8x8T(to_bfp(aie::transpose(mn, 8, 8)), bm, c);
        aie::block_vector_input_buffer_stream<bfp16ebs8, 64> xs(xt);
        for (int g = 0; g < 8; g++) {
            aie::accum<accfloat, 64> p = aie::zeros<accfloat, 64>();
            const uint8* qg = q + 128 * g;
#pragma clang loop unroll(full)
            for (int j = 0; j < 4; j += 2) {
                const aie::vector<float, 128> f = aie::to_float(aie::vector_cast<uint4>(aie::load_v<64>(qg + 32 * j)), 0);
                aie::accum<accfloat, 64> a0, a1;
                a0.from_vector(f.extract<64>(0));
                a1.from_vector(f.extract<64>(1));
                const bfp_vec x0 = xs.pop();
                const bfp_vec x1 = xs.pop();
                p = mac_8x8_8x8T(to_bfp(a0), x0, p);
                p = mac_8x8_8x8T(to_bfp(a1), x1, p);
            }
            c = aie::mac(c, p.to_vector<bf16>(), aie::load_v<64>(ss + 64 * g));
        }
        aie::store_v(acc + 64 * hp, c.to_vector<float>());
    }
}

// lane-wise fp32 of a bf16 vector
template <int N>
static inline __attribute__((always_inline)) aie::vector<float, N> to_f32(aie::vector<bf16, N> v) {
    aie::accum<accfloat, N> a(v);
    return a.template to_vector<float>();
}

// keeps the compiler from moving buffer accesses across a lock call (the other core writes those buffers)
static inline __attribute__((always_inline)) void mem_barrier() { __builtin_aie2p_sched_barrier(); }

using v16 = aie::vector<float, 16>;
static inline __attribute__((always_inline)) v16 fmul(v16 a, v16 b) { return aie::mul(a, b).to_vector<float>(); }
static inline __attribute__((always_inline)) v16 fmul(v16 a, float b) { return aie::mul(a, b).to_vector<float>(); }

// OP_ATTN helpers (one copy each: program memory; tiles go through memory to keep the register pressure down). A tile is
// lane r * 8 + t = (slot sl0 + r, token t); Rf / Lf: the row and the L_t of every lane.
using av16 = aie::vector<float, 16>;
static __attribute__((noinline)) aie::mask<16> attn_valid(int k, float sl0, float a1m, const float* Rf, const float* Lf) {
    av16 e = aie::sub(aie::broadcast<float, 16>(a1m), aie::add(aie::load_v<16>(Rf + 16 * k), aie::broadcast<float, 16>(sl0)));
    e = aie::select(e, aie::add(e, aie::broadcast<float, 16>(2048.0f)), aie::lt(e, aie::zeros<float, 16>()));
    return aie::lt(e, aie::load_v<16>(Lf + 16 * k));
}
// running max (mx) of the valid scores sv
static __attribute__((noinline)) void attn_max(float* mx, const float* sv, float sl0, float a1m, const float* Rf, const float* Lf) {
    for (int k = 0; k < 4; k++) {
        const av16 x = aie::select(aie::broadcast<float, 16>(-1e30f), aie::load_v<16>(sv + 16 * k), attn_valid(k, sl0, a1m, Rf, Lf));
        aie::store_v(mx + 16 * k, aie::max(aie::load_v<16>(mx + 16 * k), x));
    }
}
// P = 2^(s - m) of the valid lanes as bf16, its sums added to ls, the transposed bfp16 x tile to po_at
static __attribute__((noinline)) void attn_p(const float* sv, const float* mh, float* ls, float sl0, float a1m, const float* Rf, const float* Lf, uint8* po_at, bf16* tmp) {
    for (int k = 0; k < 4; k++) {
        const av16 arg = aie::min(aie::sub(aie::load_v<16>(sv + 16 * k), aie::load_v<16>(mh + 16 * k)), aie::zeros<float, 16>());
        aie::vector<bf16, 16> e = aie::exp2<bf16>(arg);
        e = aie::select(aie::zeros<bf16, 16>(), e, attn_valid(k, sl0, a1m, Rf, Lf));
        aie::store_v(ls + 16 * k, aie::add(aie::load_v<16>(ls + 16 * k), to_f32<16>(e)));
        aie::store_v(tmp + 16 * k, e);
    }
    aie::block_vector_output_buffer_stream<bfp16ebs8, 64> po((bfp16ebs8*)po_at);
    po << to_bfp(aie::transpose(aie::load_v<64>(tmp), 8, 8));
}

// sc: one scratch buffer every op carves its work areas from (the ops never overlap in time on a core). The single
// token ops' areas are at SC_*; OP_PROJ8 has its own (P8_*): the 8 tokens' x as bfp16 tiles takes most of the tile.
static constexpr int SC_X = 0, SC_ACC = 6144, SC_XN = 9216, SC_XS = 11264, SC_XR = 11392, SC_SS = 15488, SC_GU = 17536;   // bytes
static constexpr int P8_X = 0, P8_B2 = 27648, P8_ACC = 28544, P8_SS = 31616, P8_STG = 33664, SC_BYTES = 34688;
static constexpr int P8_GS = P8_ACC;   // the group sums of x (fp32, [8][K / 32]) live in acc and ss until the min tiles are built

extern "C" __attribute__((minsize)) void decode_core(uint8* w0, uint8* w1, uint8* w2, uint8* w3, float* y0, float* y1, uint8* sc, bf16* hb,
                            int32_t* tkb, int32_t row, volatile int32_t* rl) {
    bf16* const x = (bf16*)(sc + SC_X);
    float* const acc = (float*)(sc + SC_ACC);
    float* const xnr = (float*)(sc + SC_XN);
    bf16* const xs = (bf16*)(sc + SC_XS);
    bf16* const xr = (bf16*)(sc + SC_XR);
    bf16* const ss = (bf16*)(sc + SC_SS);
    float* const gu = (float*)(sc + SC_GU);
    int32_t* const tk = tkb;
    aie::set_rounding(aie::rounding_mode::conv_even);
    const int ch = row;   // the shim channel feeding this core: col + 8 row
    row >>= 3;
    uint8* const W[RING] = {w0, w1, w2, w3};
    float* const Y[2] = {y0, y1};
    int wi = 0, yi = 0;
    auto take = [&]() -> const uint8* { _lock_acquire(W_CONS); return W[wi]; };
    auto give = [&]() { _lock_release(W_PROD); if (++wi == RING) wi = 0; };
    auto y_get = [&]() -> float* { _lock_acquire(Y_PROD); return Y[yi]; };
    auto y_put = [&]() { _lock_release(Y_CONS); yi ^= 1; };
    // the task's inputs after the header words: n bytes (multiples of 32) from X_OFF on, continuing into the
    // following units (d null: skip them); `cur` / `off` = where the next read starts
    const uint8* cur = nullptr;
    int off = 0;
    auto read = [&](uint8* d, int n) __attribute__((noinline)) {
        while (n > 0) {
            if (off == UNIT) { give(); cur = take(); off = 0; }
            const int k = n < UNIT - off ? n : UNIT - off;
            if (d) {
                for (int i = 0; i < k; i += 32) aie::store_v(d + i, aie::load_v<32>(cur + off + i));
                d += k;
            }
            n -= k; off += k;
        }
    };
    for (;;) {
        cur = take();
        const volatile int* h = (const volatile int*)cur;
        const int op = h[0], a1 = h[1], a2 = h[2];
        off = X_OFF;
        if (op == OP_PROJ8) {
            const int ng = a1, ncb = a2, reps = h[3] > 1 ? h[3] : 1;
            const int nch = ncb * 4, gpr = ncb * 8;   // 64-column chunks; 32-column groups per token row
            uint8* const stg = sc + P8_STG;
            float* const gs = (float*)(sc + P8_GS);   // [token][group]
            bfp16ebs8* const xt = (bfp16ebs8*)(sc + P8_X);
            bfp16ebs8* const b2 = (bfp16ebs8*)(sc + P8_B2);
            bf16* const ss8 = (bf16*)(sc + P8_SS);
            float* const acc8 = (float*)(sc + P8_ACC);
            const bfloat16 one = bfloat16(1.0f);
            {
                aie::block_vector_output_buffer_stream<bfp16ebs8, 64> xo(xt);
                for (int c = 0; c < nch; c++) {
                    read(stg, 1024);
                    const bf16* sg = (const bf16*)stg;
                    for (int s = 0; s < 8; s++) {
                        aie::vector<bf16, 16> v0 = aie::concat(aie::load_v<8>(sg + 8 * s), aie::load_v<8>(sg + 64 + 8 * s));
                        aie::vector<bf16, 16> v1 = aie::concat(aie::load_v<8>(sg + 128 + 8 * s), aie::load_v<8>(sg + 192 + 8 * s));
                        aie::vector<bf16, 16> v2 = aie::concat(aie::load_v<8>(sg + 256 + 8 * s), aie::load_v<8>(sg + 320 + 8 * s));
                        aie::vector<bf16, 16> v3 = aie::concat(aie::load_v<8>(sg + 384 + 8 * s), aie::load_v<8>(sg + 448 + 8 * s));
                        xo << to_bfp(aie::concat(aie::concat(v0, v1), aie::concat(v2, v3)));
                    }
                    for (int m = 0; m < 8; m++)
                        for (int hh = 0; hh < 2; hh++)
                            gs[m * gpr + 2 * c + hh] = aie::reduce_add(aie::mul(aie::load_v<32>(sg + 64 * m + 32 * hh), one).to_vector<float>());
                }
                give();
            }
            {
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
            }
            for (int g = 0; g < ng; g++) {
                for (int i = 0; i < 12 * 64; i += 64) aie::store_v(acc8 + i, aie::zeros<float, 64>());
                for (int cb = 0; cb < ncb; cb++)
                    for (int b = 0; b < 3; b++) {
                        const uint8* blk = take();
                        for (int r = 0; r < reps; r++) gemv_block8(acc8 + 256 * b, blk, (const bfp16ebs8*)((const uint8*)xt + 32 * 72 * cb), (const bfp16ebs8*)((const uint8*)b2 + 72 * cb), ss8);
                        give();
                    }
                // y of token m: [32 b + 16 H + 2 r + par] = acc8[64 s + 8 r + m], s = 4 b + 2 H + par. Pair p = 2 b + H
                // (tiles 2p, 2p + 1) is y[16 p, 16 p + 16): transposed to [m][r] and zipped by par, in place, it holds
                // token m's 16 values at 128 p + 16 m
                for (int p = 0; p < 6; p++) {
                    float* const a = acc8 + 128 * p;
                    aie::vector<float, 32> t[2][2];   // [par][half] of the 8 x 8 tile: lane 8 r + m, then 8 m + r
                    for (int q = 0; q < 2; q++) {
                        t[q][0] = aie::load_v<32>(a + 64 * q);
                        t[q][1] = aie::load_v<32>(a + 64 * q + 32);
                        for (int i = 0; i < 3; i++) {   // an unzip moves the lowest lane index bit to the top
                            const auto u = aie::interleave_unzip(t[q][0], t[q][1], 1);
                            t[q][0] = u.first;
                            t[q][1] = u.second;
                        }
                    }
                    for (int hf = 0; hf < 2; hf++) {
                        const auto z = aie::interleave_zip(t[0][hf], t[1][hf], 1);
                        aie::store_v(a + 64 * hf, z.first);
                        aie::store_v(a + 64 * hf + 32, z.second);
                    }
                }
                for (int m = 0; m < 8; m++) {
                    float* y = y_get();
                    for (int p = 0; p < 6; p++) aie::store_v(y + 16 * p, aie::load_v<16>(acc8 + 128 * p + 16 * m));
                    y_put();
                }
            }
        } else if (op == OP_GEMMB) {
            const int np = a1, ncb = a2, reps = h[3] > 1 ? h[3] : 1;
            uint8* const stg = sc + P8_STG;
            bfp16ebs8* const xt = (bfp16ebs8*)(sc + P8_X);
            {
                aie::block_vector_output_buffer_stream<bfp16ebs8, 64> xo(xt);
                for (int c = 0; c < ncb * 4; c++) {
                    read(stg, 1024);
                    const bf16* sg = (const bf16*)stg;
                    for (int s = 0; s < 8; s++) {
                        aie::vector<bf16, 16> v0 = aie::concat(aie::load_v<8>(sg + 8 * s), aie::load_v<8>(sg + 64 + 8 * s));
                        aie::vector<bf16, 16> v1 = aie::concat(aie::load_v<8>(sg + 128 + 8 * s), aie::load_v<8>(sg + 192 + 8 * s));
                        aie::vector<bf16, 16> v2 = aie::concat(aie::load_v<8>(sg + 256 + 8 * s), aie::load_v<8>(sg + 320 + 8 * s));
                        aie::vector<bf16, 16> v3 = aie::concat(aie::load_v<8>(sg + 384 + 8 * s), aie::load_v<8>(sg + 448 + 8 * s));
                        xo << to_bfp(aie::concat(aie::concat(v0, v1), aie::concat(v2, v3)));
                    }
                }
                give();
            }
            for (int g = 0; g < np; g++) {
                aie::accum<accfloat, 64> p0 = aie::zeros<accfloat, 64>(), p1 = aie::zeros<accfloat, 64>();
                for (int cb = 0; cb < ncb; cb++) {
                    const uint8* u = take();
                    for (int r = 0; r < reps; r++) {
                        aie::block_vector_input_buffer_stream<bfp16ebs8, 64> ws((const bfp16ebs8*)u);
                        aie::block_vector_input_buffer_stream<bfp16ebs8, 64> xs((const bfp16ebs8*)((const uint8*)xt + 32 * 72 * cb));
#pragma clang loop unroll_count(4)
                        for (int kt = 0; kt < 32; kt++) {
                            const bfp_vec x0 = xs.pop();
                            p0 = mac_8x8_8x8T(ws.pop(), x0, p0);
                            p1 = mac_8x8_8x8T(ws.pop(), x0, p1);
                        }
                    }
                    give();
                }
                float* y = y_get();
                aie::store_v(y, p0.to_vector<float>());
                y_put();
                y = y_get();
                aie::store_v(y, p1.to_vector<float>());
                y_put();
            }
        } else if (op == OP_GEMMX) {
            const int np = a1, ncb = a2, nset = h[3], reps = h[4] > 1 ? h[4] : 1;
            uint8* const stg = sc + P8_STG;
            bfp16ebs8* const xt = (bfp16ebs8*)(sc + P8_X);
            float* const accm = (float*)(sc + P8_ACC);   // [set][half][64]
            {
                aie::block_vector_output_buffer_stream<bfp16ebs8, 64> xo(xt);
                for (int c = 0; c < nset * ncb * 4; c++) {
                    read(stg, 1024);
                    const bf16* sg = (const bf16*)stg;
                    for (int s = 0; s < 8; s++) {
                        aie::vector<bf16, 16> v0 = aie::concat(aie::load_v<8>(sg + 8 * s), aie::load_v<8>(sg + 64 + 8 * s));
                        aie::vector<bf16, 16> v1 = aie::concat(aie::load_v<8>(sg + 128 + 8 * s), aie::load_v<8>(sg + 192 + 8 * s));
                        aie::vector<bf16, 16> v2 = aie::concat(aie::load_v<8>(sg + 256 + 8 * s), aie::load_v<8>(sg + 320 + 8 * s));
                        aie::vector<bf16, 16> v3 = aie::concat(aie::load_v<8>(sg + 384 + 8 * s), aie::load_v<8>(sg + 448 + 8 * s));
                        xo << to_bfp(aie::concat(aie::concat(v0, v1), aie::concat(v2, v3)));
                    }
                }
                give();
            }
            for (int g = 0; g < np; g++) {
                for (int cb = 0; cb < ncb; cb++) {
                    const uint8* u = take();
                    for (int st = 0; st < nset; st++) {
                        aie::accum<accfloat, 64> p0 = aie::zeros<accfloat, 64>(), p1 = aie::zeros<accfloat, 64>();
                        if (cb) {
                            p0.from_vector(aie::load_v<64>(accm + st * 128));
                            p1.from_vector(aie::load_v<64>(accm + st * 128 + 64));
                        }
                        for (int r = 0; r < reps; r++) {
                            aie::block_vector_input_buffer_stream<bfp16ebs8, 64> ws((const bfp16ebs8*)u);
                            aie::block_vector_input_buffer_stream<bfp16ebs8, 64> xs((const bfp16ebs8*)((const uint8*)xt + (st * ncb + cb) * 32 * 72));
#pragma clang loop unroll_count(4)
                            for (int kt = 0; kt < 32; kt++) {
                                const bfp_vec x0 = xs.pop();
                                p0 = mac_8x8_8x8T(ws.pop(), x0, p0);
                                p1 = mac_8x8_8x8T(ws.pop(), x0, p1);
                            }
                        }
                        if (cb + 1 < ncb) {
                            aie::store_v(accm + st * 128, p0.to_vector<float>());
                            aie::store_v(accm + st * 128 + 64, p1.to_vector<float>());
                        } else {
                            float* y = y_get();
                            aie::store_v(y, p0.to_vector<float>());
                            y_put();
                            y = y_get();
                            aie::store_v(y, p1.to_vector<float>());
                            y_put();
                        }
                    }
                    give();
                }
            }
        } else if (op == OP_ATTN) {
            const int nblk = a1, slot0 = a2, a1m = h[3];
            float lane_l[8];
            for (int t = 0; t < 8; t++) lane_l[t] = (float)h[4 + t];
            uint8* const stg = sc + P8_STG;
            bfp16ebs8* const qt = (bfp16ebs8*)(sc + 0);                      // [AH h][AKT] tiles
            uint8* const pt = sc + 4608;                                      // [AH h][32] tiles
            float* const oacc = (float*)(sc + 13824);                         // [AH h][AQ q][2 half][64]
            float* const mm = (float*)(sc + 30208);                           // [AH h][64]
            float* const ll = (float*)(sc + 31232);                           // [AH h][64]
            float* const lane = (float*)(sc + 32256);                         // [64] L_t, then the row of each lane
            {
                aie::block_vector_output_buffer_stream<bfp16ebs8, 64> xo(qt);
                for (int c = 0; c < 8; c++) {
                    read(stg, 1024);
                    const bf16* sg = (const bf16*)stg;
                    for (int s = 0; s < 8; s++) {
                        aie::vector<bf16, 16> v0 = aie::concat(aie::load_v<8>(sg + 8 * s), aie::load_v<8>(sg + 64 + 8 * s));
                        aie::vector<bf16, 16> v1 = aie::concat(aie::load_v<8>(sg + 128 + 8 * s), aie::load_v<8>(sg + 192 + 8 * s));
                        aie::vector<bf16, 16> v2 = aie::concat(aie::load_v<8>(sg + 256 + 8 * s), aie::load_v<8>(sg + 320 + 8 * s));
                        aie::vector<bf16, 16> v3 = aie::concat(aie::load_v<8>(sg + 384 + 8 * s), aie::load_v<8>(sg + 448 + 8 * s));
                        xo << to_bfp(aie::concat(aie::concat(v0, v1), aie::concat(v2, v3)));
                    }
                }
                give();
            }
            for (int i = 0; i < 64; i++) lane[i] = lane_l[i & 7];
            float* const Rf = lane + 64;
            float* const sv = lane + 128;                                    // scores of one tile
            bf16* const tmpb = (bf16*)(lane + 192);
            for (int i = 0; i < 64; i++) Rf[i] = (float)(i >> 3);
            const float* const Lf = lane;
            const float a1f = (float)a1m;
            // C[ctx row 8][token 8] of the unit's tile pair (p = 0, 1) of half j for head hh
            auto scores = [&](const uint8* u, int hh, int j, aie::accum<accfloat, 64>& s0, aie::accum<accfloat, 64>& s1) __attribute__((noinline)) {
                s0 = aie::zeros<accfloat, 64>();
                s1 = aie::zeros<accfloat, 64>();
                aie::block_vector_input_buffer_stream<bfp16ebs8, 64> ws((const bfp16ebs8*)(u + j * AKT * 144));
                aie::block_vector_input_buffer_stream<bfp16ebs8, 64> xs((const bfp16ebs8*)((const uint8*)qt + hh * AKT * 72));
#pragma clang loop unroll_count(2)
                for (int kt = 0; kt < AKT; kt++) {
                    const bfp_vec x0 = xs.pop();
                    s0 = mac_8x8_8x8T(ws.pop(), x0, s0);
                    s1 = mac_8x8_8x8T(ws.pop(), x0, s1);
                }
            };
            for (int i = 0; i < AH * 64; i++) mm[i] = -1e30f;
            // pass 1: the max
            for (int uu = 0; uu < nblk * AKU; uu++) {
                const uint8* u = take();
                for (int hh = 0; hh < AH; hh++) {
                    for (int j = 0; j < AJ; j++) {
                        aie::accum<accfloat, 64> s0, s1;
                        scores(u, hh, j, s0, s1);
                        const float b0 = (float)(slot0 + ASU * uu + 16 * j);
                        aie::store_v(sv, s0.to_vector<float>());
                        attn_max(mm + hh * 64, sv, b0, a1f, Rf, Lf);
                        aie::store_v(sv, s1.to_vector<float>());
                        attn_max(mm + hh * 64, sv, b0 + 8.0f, a1f, Rf, Lf);
                    }
                }
                give();
            }
            // max over the rows, broadcast back: mm[h][r * 8 + t] = max_r
            for (int hh = 0; hh < AH; hh++) {
                float* m = mm + hh * 64;
                for (int t = 0; t < 8; t++) {
                    float x = m[t];
                    for (int r = 1; r < 8; r++) x = x > m[r * 8 + t] ? x : m[r * 8 + t];
                    for (int r = 0; r < 8; r++) m[r * 8 + t] = x;
                }
            }
            for (int i = 0; i < AH * 64; i++) ll[i] = 0.0f;
            // pass 2
            for (int b = 0; b < nblk; b++) {
                for (int uu = 0; uu < AKU; uu++) {
                    const uint8* u = take();
                    for (int hh = 0; hh < AH; hh++) {
                        for (int j = 0; j < AJ; j++) {
                            aie::accum<accfloat, 64> s0, s1;
                            scores(u, hh, j, s0, s1);
                            const float b0 = (float)(slot0 + 256 * b + ASU * uu + 16 * j);
                            const int ti = hh * 32 + (ASU / 8) * uu + 2 * j;   // the P tile of slots b0 .. b0 + 7
                            aie::store_v(sv, s0.to_vector<float>());
                            attn_p(sv, mm + hh * 64, ll + hh * 64, b0, a1f, Rf, Lf, pt + ti * 72, tmpb);
                            aie::store_v(sv, s1.to_vector<float>());
                            attn_p(sv, mm + hh * 64, ll + hh * 64, b0 + 8.0f, a1f, Rf, Lf, pt + (ti + 1) * 72, tmpb);
                        }
                    }
                    give();
                }
                for (int q = 0; q < AQ; q++) {
                    const uint8* u = take();
                    for (int hh = 0; hh < AH; hh++) {
                        float* oa = oacc + (hh * AQ + q) * 128;
                        aie::accum<accfloat, 64> v0 = aie::zeros<accfloat, 64>(), v1 = aie::zeros<accfloat, 64>();
                        if (b) {
                            v0.from_vector(aie::load_v<64>(oa));
                            v1.from_vector(aie::load_v<64>(oa + 64));
                        }
                        aie::block_vector_input_buffer_stream<bfp16ebs8, 64> ws((const bfp16ebs8*)u);
                        aie::block_vector_input_buffer_stream<bfp16ebs8, 64> xs((const bfp16ebs8*)(pt + hh * 32 * 72));
#pragma clang loop unroll_count(2)
                        for (int kt = 0; kt < 32; kt++) {
                            const bfp_vec x0 = xs.pop();
                            v0 = mac_8x8_8x8T(ws.pop(), x0, v0);
                            v1 = mac_8x8_8x8T(ws.pop(), x0, v1);
                        }
                        aie::store_v(oa, v0.to_vector<float>());
                        aie::store_v(oa + 64, v1.to_vector<float>());
                    }
                    give();
                }
            }
            for (int i = 0; i < AH * AQ * 2; i++) {
                float* y = y_get();
                aie::store_v(y, aie::load_v<64>(oacc + i * 64));
                y_put();
            }
            {
                float* y = y_get();
                for (int hh = 0; hh < AH; hh++)
                    for (int t = 0; t < 8; t++) {
                        float l = 0;
                        for (int r = 0; r < 8; r++) l += ll[hh * 64 + r * 8 + t];
                        y[hh * 8 + t] = mm[hh * 64 + t];
                        y[32 + hh * 8 + t] = l;
                    }
                y_put();
            }
        } else if (op == OP_ROUTER) {
            // 8 rows of the fp32 router as bf16 hi + lo: x hi (2304) then x lo (2304, into gu) after the header,
            // then 16 units, row r in units 2 r and 2 r + 1: 18 granule pairs (hi, lo: 64 bf16 each) of column
            // chunks kc = 18 h + k, then 128 bytes padding. logit = Whi xhi + Whi xlo + Wlo xhi, fp32 accumulation
            // in registers; one y unit, y[i] = logit of row i
            bf16* xlo = (bf16*)gu;
            read((uint8*)x, 2304 * 2);
            read((uint8*)xlo, 2304 * 2);
            give();
            alignas(aie::vector_decl_align) float lg[8];
            for (int r = 0; r < 8; r++) {
                aie::accum<accfloat, 64> c0 = aie::zeros<accfloat, 64>(), c1 = c0, c2 = c0;
                for (int h = 0; h < 2; h++) {
                    const uint8* u = take();
                    const bf16* xh = x + 1152 * h;
                    const bf16* xl = xlo + 1152 * h;
                    for (int k = 0; k < 18; k++) {
                        const aie::vector<bf16, 64> wh = aie::load_v<64>((const bf16*)(u + 256 * k)), wl = aie::load_v<64>((const bf16*)(u + 256 * k + 128));
                        const aie::vector<bf16, 64> a = aie::load_v<64>(xh + 64 * k), b = aie::load_v<64>(xl + 64 * k);
                        c0 = aie::mac(c0, wh, a);
                        c1 = aie::mac(c1, wh, b);
                        c2 = aie::mac(c2, wl, a);
                    }
                    give();
                }
                lg[r] = aie::reduce_add(aie::add(aie::add(c0.to_vector<float>(), c1.to_vector<float>()), c2.to_vector<float>()));
            }
            float* y = y_get();
            for (int i = 0; i < 8; i++) y[i] = lg[i];
            y_put();
        } else if (op == OP_TOPK) {
            // core (0, 3): bias (128 fp32) after the header, then 2 units of router y units (16 x 96 floats, the
            // logits at y[8 c .. 8 c + 8)); the hub routes (sigmoid, top 8 on p + bias, w = p / sum * 8) and
            // dispatches the experts; its ids (int32) and weights come back as one y unit
            float* logits = gu;
            float* bias = gu + 128;
            read((uint8*)bias, 512);
            give();
            int c = 0, o = 0;
            for (int k = 0; k < 2; k++) {
                const uint8* u = take();
                for (; c < 16 && o + 32 <= UNIT; c++, o += 384)
                    aie::store_v(logits + 8 * c, aie::load_v<8>((const float*)(u + o)));
                o -= UNIT;
                give();
            }
            // the hub (tile above) routes: tk = [logits 128][bias 128][ids 8][weights 8]
            _up_lock_acquire(TK_PROD);
            mem_barrier();
            for (int i = 0; i < 256; i += 16) aie::store_v((float*)tk + i, aie::load_v<16>(gu + i));
            mem_barrier();
            _up_lock_release(TK_CONS);
            _up_lock_acquire(TK_DONE);
            mem_barrier();
            float* y = y_get();
            aie::store_v(y, aie::load_v<16>((const float*)tk + 256));
            y_put();
            mem_barrier();
            _up_lock_release(TK_PROD);
        } else if (op >= OP_GLUE) {
            rl[0] = wi;
            rl[1] = yi;
            mem_barrier();
            _lock_release(GL_GO);
            _lock_acquire(GL_DONE);
            mem_barrier();
            wi = rl[0];
            yi = rl[1];
        }
    }
}
