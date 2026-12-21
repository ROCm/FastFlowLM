// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

// 8-token Q4_K lm_head of Muse-Glimmer-1.5-30B (the verify batch), from FLM_Xclbin/Qwen3_5/lm_head8: y[token][row] =
// sum_k W[row][k] x[token][k] for 8 tokens at once, W the FLM Q4_K lm_head of the one-token kernel (../lm_head_npu_bin,
// kernel/q4k_core.h), streamed in the same blocks and the same order, so both kernels read one weight buffer. Per
// 32 x 256 block and row r, group g (32 k):
//     w = S[r] s'[g][r] q  +  M[r] m'[g][r]          (q uint4, s' and m' uint8, S and M bf16)
// Native mmul (mac_8x8_8x8T, bfp16ebs8): an 8 row x 8 k tile of q (exact in bfp16) is built once per tile and
// multiplied by the 8 tokens' x tiles, x resident as two bfp16 tiles per k8 (hi and the residual lo). The four k8
// tiles of a group accumulate in one fp32 accumulator that meets s' through the 2-limb bf16 product (~17 bits); S
// meets the group sum once per block the same way. The min path is one more mmul per block and row tile: the 8
// tokens' per-group x sums (host-packed as hi and lo bfp16 tiles) times m', with m' split into its high and low
// nibble so each half is exact in bfp16 (an int8 mantissa holds at most 127).
//
// K passes: 8 tokens' x at D 6656 (~120 KB) does not fit in a core, so K is cut into LMH_KPASS passes of KPB blocks.
// Pass p brings its x chunk, then streams every round's weight blocks p KPB .. p KPB + KPB - 1 and writes one fp32
// partial y per round; the host adds the passes' partials. With LMH_KPASS 1 this is one pass over the whole head.
//   x   : per pass [hi tiles: KPB 32 x 72 B][lo tiles][sum hi tiles: KPB x 72 B][sum lo tiles], padded to 64 B; a
//         tile = [token 8][exponent byte, 8 int8 mantissas] (value m * 2^(e - 133)); x tile kt covers k = 8 kt ..,
//         sum tile b holds [token][group] = sum of the 32 decoded x (hi + lo) of group g of block b
//   w   : [scales u8 [g 8][row 32]][mins u8 [g 8][row 32]][qs: column-major nibbles, column c = 16 B, row r at byte
//         c * 16 + r / 2, even rows in the low nibble][S bf16 [32]][M bf16 [32]]
//   y   : per pass and round, fp32 [row tile 4][token 8][row 8] (64 floats per row tile)

#include <aie_api/aie.hpp>
#include "common.h"
#include "aie_kernel_utils.h"
#include "bf16_limb_math.hpp"

#ifndef LMH_D
#define LMH_D 6656
#endif
#ifndef LMH_VOCAB
#define LMH_VOCAB 202048
#endif
#ifndef LMH_KPASS
#define LMH_KPASS 3
#endif

constexpr int M_PER_ROUND = 32 * 32;
constexpr int VOCAB_PADDED = (LMH_VOCAB + M_PER_ROUND - 1) / M_PER_ROUND * M_PER_ROUND;
constexpr int ROUNDS = VOCAB_PADDED / M_PER_ROUND;
constexpr int K_BLOCKS = LMH_D / 256;
constexpr int KPB = (K_BLOCKS + LMH_KPASS - 1) / LMH_KPASS;   // k blocks per pass (the last pass may hold fewer)
constexpr int X_TILES_BYTES = KPB * 32 * 72;   // one of a pass's two x tile sets
constexpr int XS_TILES_BYTES = KPB * 72;       // one of a pass's two group-sum tile sets
static_assert(LMH_D % 256 == 0);

constexpr int W_SCALES = 0, W_MINS = 256, W_QS = 512, W_S = 4608, W_M = 4672;

using bfp_vec = aie::block_vector<bfp16ebs8, 64>;

// small non-negative integers (< 128) straight into bfp16 mantissas: every block exponent 133 + log2(scale), so the
// value is mantissa * scale, exactly
static inline __attribute__((always_inline)) v64bfp16ebs8 int_bfp(aie::vector<uint8, 64> m, int e) {
    const int e4 = e * 0x01010101;
    v64bfp16ebs8 b = insert(insert(v64bfp16ebs8{}, 0, e4), 1, e4);
    return insert(b, (v64int8)aie::vector_cast<int8>(m));
}

// lane t * 8 + r = v[r]
static inline __attribute__((always_inline)) aie::vector<bf16, 64> rep8(aie::vector<bf16, 8> v) {
    aie::vector<bf16, 16> v16 = aie::concat(v, v);
    aie::vector<bf16, 32> v32 = aie::concat(v16, v16);
    return aie::concat(v32, v32);
}

// The 32 rows of a column are four 4-byte words, one per row tile. Regroup each k8 tile of qs (128 B: [column 8]
// [row tile 4] words) in place to [row tile 4][column 8] words, so that an (rt, kt) tile is 32 contiguous bytes,
// [k 8][row 8] nibbles.
static inline __attribute__((always_inline)) void regroup_qs(uint8_t* qs) {
    for (int kt = 0; kt < 32; kt++) {
        uint8_t* p = qs + 128 * kt;
        const aie::vector<uint32, 16> a = aie::load_v<16>((const uint32*)p);
        const aie::vector<uint32, 16> b = aie::load_v<16>((const uint32*)(p + 64));
        const auto [e, o] = aie::interleave_unzip(a, b, 1);           // e: row tiles 0, 2; o: 1, 3 ([column][2])
        const auto [r0, r2] = aie::interleave_unzip(e.extract<8>(0), e.extract<8>(1), 1);
        const auto [r1, r3] = aie::interleave_unzip(o.extract<8>(0), o.extract<8>(1), 1);
        aie::store_v((uint32*)p, aie::concat(r0, r1));
        aie::store_v((uint32*)(p + 64), aie::concat(r2, r3));
    }
}

constexpr int x_prod_lock = 0;
constexpr int x_cons_lock = 1;
constexpr int w_prod_lock = 2;
constexpr int w_cons_lock = 3;
constexpr int y_prod_lock = 4;
constexpr int y_cons_lock = 5;

extern "C" {
void qmm8(float* y_ping, float* y_pong, uint8_t* w_ping, uint8_t* w_pong, uint8_t* x) {
    uint8_t* const x_hi = x;
    uint8_t* const x_lo = x + X_TILES_BYTES;
    uint8_t* const xs_hi = x + 2 * X_TILES_BYTES;
    uint8_t* const xs_lo = x + 2 * X_TILES_BYTES + XS_TILES_BYTES;
    // Peano's CDO loader does not zero .bss; keep the ping/pong selectors in .data.
#if !defined(__chess__)
    __attribute__((section(".data")))
#endif
    static bool is_y_ping = false;
#if !defined(__chess__)
    __attribute__((section(".data")))
#endif
    static bool is_w_ping = false;

    alignas(aie::vector_decl_align) bf16 scb[256];   // s' of the current block as bf16, [g 8][row 32]

    for (int p = 0; p < LMH_KPASS; p++) {
        const int nk = K_BLOCKS - p * KPB < KPB ? K_BLOCKS - p * KPB : KPB;
        _lock_acquire(x_cons_lock);
        for (int r = 0; r < ROUNDS; r++) {
            // the round's partial y accumulates in place in its output buffer
            _lock_acquire(y_prod_lock);
            is_y_ping = !is_y_ping;
            float* y_acc = is_y_ping ? y_ping : y_pong;
            for (int i = 0; i < 256; i += 64) aie::store_v(y_acc + i, aie::zeros<float, 64>());
            for (int k = 0; k < nk; k++) {
                _lock_acquire(w_cons_lock);
                is_w_ping = !is_w_ping;
                uint8_t* w = is_w_ping ? w_ping : w_pong;
                uint8_t* qs = w + W_QS;
                const bf16* S = (const bf16*)(w + W_S);
                const bf16* M = (const bf16*)(w + W_M);
                const uint8_t* xh = x_hi + 32 * 72 * k;
                const uint8_t* xl = x_lo + 32 * 72 * k;

                regroup_qs(qs);
                for (int i = 0; i < 256; i += 64) {
                    aie::accum<accfloat, 64> a;
                    a.from_vector(aie::to_float(aie::load_v<64>(w + W_SCALES + i), 0));
                    aie::store_v(scb + i, a.template to_vector<bf16>());
                }
                // m' per row tile as [g 8][row 8] bytes: the mins are [g 8][row tile 4][row 8], 8-byte words [g][rt]
                const aie::vector<uint32, 32> m0 = aie::load_v<32>((const uint32*)(w + W_MINS));
                const aie::vector<uint32, 32> m1 = aie::load_v<32>((const uint32*)(w + W_MINS + 128));
                const auto [me, mo] = aie::interleave_unzip(m0, m1, 2);
                const auto [mt0, mt2] = aie::interleave_unzip(me.extract<16>(0), me.extract<16>(1), 2);
                const auto [mt1, mt3] = aie::interleave_unzip(mo.extract<16>(0), mo.extract<16>(1), 2);
                const aie::vector<uint32, 16> mrt[4] = {mt0, mt1, mt2, mt3};

                aie::block_vector_input_buffer_stream<bfp16ebs8, 64> ssh((const bfp16ebs8*)(xs_hi + 72 * k));
                aie::block_vector_input_buffer_stream<bfp16ebs8, 64> ssl((const bfp16ebs8*)(xs_lo + 72 * k));
                const bfp_vec xsh = ssh.pop();
                const bfp_vec xsl = ssl.pop();

                for (int rt = 0; rt < 4; rt++) {
                    aie::block_vector_input_buffer_stream<bfp16ebs8, 64> sh((const bfp16ebs8*)xh), sl((const bfp16ebs8*)xl);
                    aie::accum<accfloat, 64> acc_s = aie::zeros<accfloat, 64>();
                    for (int g = 0; g < 8; g++) {
                        // hi and lo x into one accumulator (the kernel is bound by the weight stream, so the lo pass
                        // costs no time)
                        aie::accum<accfloat, 64> pa = aie::zeros<accfloat, 64>();
#pragma clang loop unroll(full)
                        for (int kk = 0; kk < 4; kk++) {
                            const aie::vector<uint4, 64> nib = aie::load_v<64>((const uint4*)(qs + 128 * (4 * g + kk) + 32 * rt));
                            const v64bfp16ebs8 wt = int_bfp(aie::transpose(aie::unpack(nib), 8, 8), 133);   // [row 8][k 8]
                            pa = mac_8x8_8x8T(sh.pop(), wt, pa);
                            pa = mac_8x8_8x8T(sl.pop(), wt, pa);
                        }
                        acc_s = bf16_limb::mac_f32_bf16_low<64>(acc_s, pa.template to_vector<float>(), rep8(aie::load_v<8>(scb + 32 * g + 8 * rt)));
                    }
                    // min path: [token][g] x sums times m' [row][g], high and low nibble of m' apart
                    const aie::vector<uint8, 64> mg = aie::transpose(aie::vector_cast<uint8>(mrt[rt]), 8, 8);   // [row 8][g 8]
                    const v64bfp16ebs8 mh = int_bfp(aie::downshift(mg, 4), 137);   // high nibble x 16
                    const v64bfp16ebs8 ml = int_bfp(aie::bit_and(mg, aie::broadcast<uint8, 64>((uint8)0x0F)), 133);
                    aie::accum<accfloat, 64> acc_m = aie::zeros<accfloat, 64>();
                    acc_m = mac_8x8_8x8T(xsl, ml, acc_m);
                    acc_m = mac_8x8_8x8T(xsh, ml, acc_m);
                    acc_m = mac_8x8_8x8T(xsl, mh, acc_m);
                    acc_m = mac_8x8_8x8T(xsh, mh, acc_m);

                    // the y accumulator is only loaded here, so it does not hold one of the five accumulator
                    // registers through the group loop
                    aie::accum<accfloat, 64> c;
                    c.from_vector(aie::load_v<64>(y_acc + 64 * rt));
                    c = bf16_limb::mac_f32_bf16_low<64>(c, acc_m.template to_vector<float>(), rep8(aie::load_v<8>(M + 8 * rt)));
                    c = bf16_limb::mac_f32_bf16_low<64>(c, acc_s.template to_vector<float>(), rep8(aie::load_v<8>(S + 8 * rt)));
                    aie::store_v(y_acc + 64 * rt, c.template to_vector<float>());
                }
                _lock_release(w_prod_lock);
            }
            _lock_release(y_cons_lock);
        }
        _lock_release(x_prod_lock);
    }
}
}
