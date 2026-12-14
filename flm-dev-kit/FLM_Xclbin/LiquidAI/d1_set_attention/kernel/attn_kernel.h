// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Portions of this file consist of AI-generated content.

#ifndef ATTN_KERNEL_H
#define ATTN_KERNEL_H
#include <aie_api/aie.hpp>
#include "common.h"
#include <math.h>

// exp(s - max) fused with the 16x16 -> 8x8x4 reordering that s_to_bfp / fv_bfp / calculate_l
// expect, so S is read and written once instead of twice.
// S is [8 K sub-chunks][lq q rows][lk], and qk_bfp emits it as NG stacked
// copies of the same 256-element pattern, so we walk it 256 elements at a time.
void apply_softmax_and_reorder(
    bf16*__restrict pS,
    bf16*__restrict new_m_local
){
    constexpr int NG = lq / 16;  // 256-element patterns per K sub-chunk

    for (int g = 0; g < NG; g++){
        bf16 *pm = new_m_local + g * 16;
        // One 64-lane broadcast of the row maxima per group of 4 q rows,
        // hoisted out of the sub-chunk loop.
        aie::vector<bf16, 64> M0 = aie::concat(aie::broadcast<bf16, 16>(pm[0]), aie::broadcast<bf16, 16>(pm[1]),
                                               aie::broadcast<bf16, 16>(pm[2]), aie::broadcast<bf16, 16>(pm[3]));
        aie::vector<bf16, 64> M1 = aie::concat(aie::broadcast<bf16, 16>(pm[4]), aie::broadcast<bf16, 16>(pm[5]),
                                               aie::broadcast<bf16, 16>(pm[6]), aie::broadcast<bf16, 16>(pm[7]));
        aie::vector<bf16, 64> M2 = aie::concat(aie::broadcast<bf16, 16>(pm[8]), aie::broadcast<bf16, 16>(pm[9]),
                                               aie::broadcast<bf16, 16>(pm[10]), aie::broadcast<bf16, 16>(pm[11]));
        aie::vector<bf16, 64> M3 = aie::concat(aie::broadcast<bf16, 16>(pm[12]), aie::broadcast<bf16, 16>(pm[13]),
                                               aie::broadcast<bf16, 16>(pm[14]), aie::broadcast<bf16, 16>(pm[15]));

        for (int j = 0; j < 8; j++){
            bf16 *pS1 = pS + (j * NG + g) * 256;

            aie::vector<bf16, 64> S0 = aie::load_v<64>(pS1);
            aie::vector<bf16, 64> S1 = aie::load_v<64>(pS1 + 64);
            aie::vector<bf16, 64> S2 = aie::load_v<64>(pS1 + 128);
            aie::vector<bf16, 64> S3 = aie::load_v<64>(pS1 + 192);

            aie::accum<accfloat, 64> A0 = aie::mul(aie::sub(S0, M0), exp_scale);
            aie::accum<accfloat, 64> A1 = aie::mul(aie::sub(S1, M1), exp_scale);
            aie::accum<accfloat, 64> A2 = aie::mul(aie::sub(S2, M2), exp_scale);
            aie::accum<accfloat, 64> A3 = aie::mul(aie::sub(S3, M3), exp_scale);

            S0 = aie::exp2<bf16>(A0.template to_vector<float>());
            S1 = aie::exp2<bf16>(A1.template to_vector<float>());
            S2 = aie::exp2<bf16>(A2.template to_vector<float>());
            S3 = aie::exp2<bf16>(A3.template to_vector<float>());

            aie::store_v(pS1,       aie::concat(aie::filter_even(S0, 8), aie::filter_even(S1, 8)));
            aie::store_v(pS1 + 64,  aie::concat(aie::filter_odd(S0, 8),  aie::filter_odd(S1, 8)));
            aie::store_v(pS1 + 128, aie::concat(aie::filter_even(S2, 8), aie::filter_even(S3, 8)));
            aie::store_v(pS1 + 192, aie::concat(aie::filter_odd(S2, 8),  aie::filter_odd(S3, 8)));
        }
    }
}

#if defined(__chess__)
// Two q rows per iteration: 32 bf16 lanes is the native ALU width, 16 was half of it.
alignas(aie::vector_decl_align) int idx_array[32] = {15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0,
                                                     15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0};
#endif
void apply_mask_and_get_max(
    bf16*__restrict pS,
    bf16*__restrict m,
    int pointer_block_inner_k,
    int pointer_block_inner_q,
    int pointer_block_inner_k_current
){
#ifndef __chess__
    // Build the index at runtime instead of reading a statically-initialized
    // global. Under Peano (llvm-aie) the global's init data lands in a combined
    // .data/.bss PT_LOAD with FileSiz<MemSiz that the aie-rt CDO loader does not
    // initialize correctly (reads as garbage); chess loads it fine.
    alignas(aie::vector_decl_align) int idx_buf[32];
    for (int z = 0; z < 32; z++) idx_buf[z] = 15 - (z & 15);
    aie::vector<int, 32> idx_vec = aie::load_v<32>(idx_buf);
#else
    aie::vector<int, 32> idx_vec = aie::load_v<32>(idx_array);
#endif
    aie::vector<int, 32> l_vec = aie::add(aie::broadcast<int, 32>(pointer_block_inner_k), idx_vec);
    aie::vector<int, 32> r_vec = aie::add(aie::broadcast<int, 32>(pointer_block_inner_q), idx_vec);

    for (int i = 0; i < lq; i += 2){
        aie::vector<int, 32> cur_vec =
            aie::concat(aie::broadcast<int, 16>(pointer_block_inner_k_current + 15 - i),
                        aie::broadcast<int, 16>(pointer_block_inner_k_current + 14 - i));
        aie::mask<32> mask_l = aie::gt(cur_vec, l_vec);
        aie::mask<32> mask_r = aie::le(cur_vec, r_vec);

        aie::vector<bf16, 32> In_vec = aie::load_v<32>(pS);
        aie::vector<bf16, 32> s_vec = aie::select(bf16(-0x1.FEp127f), In_vec, mask_r);
        s_vec = aie::select(bf16(-0x1.FEp127f), s_vec, mask_l);

        aie::vector<bf16, 32> m_vec = aie::load_v<32>(m);
        aie::vector<bf16, 32> m_vec_new = aie::max(m_vec, s_vec);
        aie::store_v(pS, s_vec);
        aie::store_v(m, m_vec_new);
        pS += 2 * lk;
        m += 2 * lk;
    }
}

// d1 set mask. The RTP words past slot 0 of the three int[8] RTP buffers carry the packing:
//   window_size_buffer: [0] n (real tokens), [1] mode (1 set, 2 tree), [2] ng (questions, <= 16), [3..7] e0..e4
//   L_begin_buffer[1..7]: e5..e11,  L_end_buffer[1..7]: e12..e18
// e0 = S (state length) < e1 < ... < e_ng: question g owns tokens [e_g, e_g+1).
static inline int set_edge(int g, const int* Lb, const int* Le, const int* W) {
    return g < 5 ? W[3 + g] : (g < 12 ? Lb[g - 4] : Le[g - 11]);
}

// Key range of this core's lq query rows: a row keeps the keys below hi that are in the state [0, S) or at or
// past lo. Set mode (1): a state row (and a padding row) sees [0, n), a question row the state and its own
// question. Tree mode (2): the same, causally: a real row q also stops at hi = q + 1 (the state is the trunk,
// every question a branch on it; with S = 0 the questions are independent packed rows).
void set_row_ranges(int* lo, int* hi, int q0, int n, const int* Lb, const int* Le, const int* W) {
    const bool tree = W[1] == 2;
    const int ng = W[2];
    const int S = W[3];
    const int end = set_edge(ng, Lb, Le, W);
    for (int r = 0; r < lq; r++) {
        const int q = q0 + r;
        lo[r] = 0;
        hi[r] = n;
        if (q >= end) continue;   // padding
        if (tree) hi[r] = q + 1;
        if (q < S) continue;
        int a = S;
        for (int g = 1; g <= ng; g++) {
            const int b = set_edge(g, Lb, Le, W);
            if (q < b) { lo[r] = a; hi[r] = tree ? q + 1 : b; break; }
            a = b;
        }
    }
}

// Score tile [query row][key lane], key = k_current + lane: keep key < hi_row & (key < S | key >= lo_row).
// hi <= n and S <= n, so padding keys (>= n) are always masked. all_valid: every key below it is kept by every
// row (set mode S; tree mode min(S, q0 + 1)), so such tiles skip the mask.
void apply_set_mask_and_get_max(
    bf16*__restrict pS,
    bf16*__restrict m,
    int S,
    int all_valid,
    const int* lo,
    const int* hi,
    int pointer_block_inner_k_current
){
    if (pointer_block_inner_k_current + lk <= all_valid) {
        for (int i = 0; i < lq; i += 4) {
            aie::store_v(m, aie::max(aie::load_v<64>(m), aie::load_v<64>(pS)));
            pS += 4 * lk;
            m += 4 * lk;
        }
        return;
    }
    alignas(aie::vector_decl_align) int idx_buf[16];
    for (int z = 0; z < 16; z++) idx_buf[z] = z;
    aie::vector<int, lk> key_vec = aie::add(aie::broadcast<int, lk>(pointer_block_inner_k_current), aie::load_v<16>(idx_buf));
    aie::mask<lk> in_state = aie::lt(key_vec, aie::broadcast<int, lk>(S));
    for (int i = 0; i < lq; i++){
        aie::mask<lk> valid = aie::lt(key_vec, aie::broadcast<int, lk>(hi[i])) &
                              (in_state | aie::ge(key_vec, aie::broadcast<int, lk>(lo[i])));
        aie::vector<bf16, lk> In_vec = aie::load_v<lk>(pS);
        aie::vector<bf16, lk> s_vec = aie::select(bf16(-0x1.FEp127f), In_vec, valid);
        aie::vector<bf16, lk> m_vec = aie::load_v<lk>(m);
        aie::store_v(pS, s_vec);
        aie::store_v(m, aie::max(m_vec, s_vec));
        pS += lk;
        m += lk;
    }
}

void calculate_c(float* c, bf16* prev_m_local, bf16* new_m_local) {
    // correct = exp(m_left - max), one lq-wide exp2 instead of lq scalar ones
    aie::vector<bf16, lq> prev_vec = aie::load_v<lq>(prev_m_local);
    aie::vector<bf16, lq> new_vec = aie::load_v<lq>(new_m_local);
    aie::accum<accfloat, lq> diff_acc = aie::mul(aie::sub(prev_vec, new_vec), exp_scale);
    aie::vector<bf16, lq> correct_vec = aie::exp2<bf16>(diff_acc.template to_vector<float>());
    aie::accum<accfloat, lq> correct_acc;
    correct_acc.from_vector(correct_vec);
    aie::store_v(c, correct_acc.template to_vector<float>());
}

void calculate_l(float* l, float*__restrict c, bf16*__restrict pS) {
    // l = correct * l_left + sum(f)
    using MMUL = aie::mmul<8, 8, 8, bf16, bf16, accauto>;
    constexpr int NG = lq / 16;

    aie::vector<bf16, 64> Ones = aie::broadcast<bf16, 64>(1.0f);

    for (int g = 0; g < NG; g++){
        aie::vector<bf16, MMUL::size_C> acc_C0 = aie::zeros<bf16, MMUL::size_C>();
        aie::vector<bf16, MMUL::size_C> acc_C1 = aie::zeros<bf16, MMUL::size_C>();
        MMUL C0(acc_C0);
        MMUL C1(acc_C1);

        for (int b = 0; b < 8; b++){
            bf16 *pS1 = pS + (b * NG + g) * 256;
            aie::vector<bf16, 64> S0 = aie::load_v<64>(pS1);
            aie::vector<bf16, 64> S1 = aie::load_v<64>(pS1 + 64);
            aie::vector<bf16, 64> S2 = aie::load_v<64>(pS1 + 128);
            aie::vector<bf16, 64> S3 = aie::load_v<64>(pS1 + 192);

            C0.mac(S0, Ones);
            C1.mac(S2, Ones);

            C0.mac(S1, Ones);
            C1.mac(S3, Ones);
        }

        auto sum0 = aie::filter_even(C0.template to_vector<float>(), 4);
        auto sum00 = aie::filter_even(sum0, 2);
        auto sum01 = aie::filter_even(sum00, 1);
        auto sum1 = aie::filter_even(C1.template to_vector<float>(), 4);
        auto sum10 = aie::filter_even(sum1, 2);
        auto sum11 = aie::filter_even(sum10, 1);
        auto sum2 = aie::concat(sum01, sum11);
        aie::accum<accfloat, 16> sum;
        sum.from_vector(sum2);

        aie::vector<float, 16> c_float32 = aie::load_v<16>(c + g * 16);
        aie::vector<float, 16> l_float32 = aie::load_v<16>(l + g * 16);

        aie::accum<accfloat, 16> l_out;
        l_out = mac_elem_16_accuracy_safe(l_float32, c_float32, sum, 0, 0, 0);
        aie::store_v(l + g * 16, l_out.template to_vector<float>());
    }
}

void calculate_y(float* y, float* c) {
    // calculate y
    for (int i = 0; i < lq / 8; i++)
    chess_prepare_for_pipelining chess_loop_range(2, ) {
        aie::vector<float, 8> c0 = aie::broadcast<float, 8>(c[i * 8]);
        aie::vector<float, 8> c1 = aie::broadcast<float, 8>(c[i * 8 + 1]);
        aie::vector<float, 8> c2 = aie::broadcast<float, 8>(c[i * 8 + 2]);
        aie::vector<float, 8> c3 = aie::broadcast<float, 8>(c[i * 8 + 3]);  
        aie::vector<float, 8> c4 = aie::broadcast<float, 8>(c[i * 8 + 4]);  
        aie::vector<float, 8> c5 = aie::broadcast<float, 8>(c[i * 8 + 5]);  
        aie::vector<float, 8> c6 = aie::broadcast<float, 8>(c[i * 8 + 6]);  
        aie::vector<float, 8> c7 = aie::broadcast<float, 8>(c[i * 8 + 7]);  
        aie::vector<float, 64> CORRECT = aie::concat(c0, c1, c2, c3, c4, c5, c6, c7);

        float* pY = y + i * 8 * dh;
        for (unsigned j = 0; j < dh / 8; j += 1){
            aie::vector<float, 64> Y = aie::load_v<64>(pY);
            aie::accum<accfloat, 64> ACC_Y = aie::mul(CORRECT, Y);
            aie::store_v(pY, ACC_Y.template to_vector<float>());
            pY += 64;
        }
    }
}

void scale_div_aie(bf16* o, bf16 *l, float *y) {
    constexpr int vec_factor = 64;

    // organize l
    aie::vector<bf16, 8> L0 = aie::broadcast<bf16, 8>(l[0]);
    aie::vector<bf16, 8> L1 = aie::broadcast<bf16, 8>(l[1]);
    aie::vector<bf16, 8> L2 = aie::broadcast<bf16, 8>(l[2]);
    aie::vector<bf16, 8> L3 = aie::broadcast<bf16, 8>(l[3]);
    aie::vector<bf16, 8> L4 = aie::broadcast<bf16, 8>(l[4]);
    aie::vector<bf16, 8> L5 = aie::broadcast<bf16, 8>(l[5]);
    aie::vector<bf16, 8> L6 = aie::broadcast<bf16, 8>(l[6]);
    aie::vector<bf16, 8> L7 = aie::broadcast<bf16, 8>(l[7]);

    auto LL00 = aie::concat(L0, L1, L2, L3, L4, L5, L6, L7);

    aie::vector<float, vec_factor> Y00 = aie::load_v<vec_factor>(y);
    aie::accum<accfloat, vec_factor> Y00_acc;
    Y00_acc.from_vector(Y00);
    aie::accum<accfloat, vec_factor> AL00 = aie::mul(Y00_acc.template to_vector<bf16>(), LL00);
    aie::store_v(o, AL00.template to_vector<bf16>());
}

// Native bfp16 qk / fv. A bf16 aie::mmul under AIE_API_EMULATE_BFLOAT16_MMUL_WITH_BFP16 converts both
// operands to bfp16 on every mac (and transposes B first): 2 conversions per 8x8x8 mac. Here every operand
// tile is converted once into a bfp16 buffer (72 B tiles) and the macs read it directly. The tiles and the
// order of the macs are the ones the emulated mmul uses, so the scores and the output do not change.
static constexpr int BFP_TILE = 72;

static inline aie::accum<accfloat, 64> bf_acc(const bf16 *p) {
    return aie::accum<accfloat, 64>(aie::load_v<64>(p));
}

// q (this core's lq x dh, tiles [z lq/8][i dh/8]) -> [zp lq/16][i dh/8][r 2] bfp16 A tiles
static __attribute__((noinline)) void q_to_bfp(uint8_t *__restrict qb, const bf16 *__restrict q) {
    aie::block_vector_output_buffer_stream<bfp16ebs8, 64> o((bfp16ebs8 *)qb);
    for (int zp = 0; zp < lq / 16; zp++)
        for (int i = 0; i < dh / 8; i++) {
            o << ::to_v64bfp16ebs8(bf_acc(q + ((2 * zp) * (dh / 8) + i) * 64));
            o << ::to_v64bfp16ebs8(bf_acc(q + ((2 * zp + 1) * (dh / 8) + i) * 64));
        }
}

// K / V arrive from the host as bfp16 tiles (d1_attn::pack_kv): per 16-key block K as [i dh/8][j lk/8] tiles of
// [key][dh] (the transposed B operand of mac_8x8_8x8T), then V as [j dh/8][kb lk/8] tiles of [dh][key].

// S of one K sub-chunk (lq/16 groups of 4 reordered tiles) -> bfp16 A tiles, same order
static __attribute__((noinline)) void s_to_bfp(uint8_t *__restrict sb, const bf16 *__restrict s) {
    aie::block_vector_output_buffer_stream<bfp16ebs8, 64> o((bfp16ebs8 *)sb);
    for (int t = 0; t < (lq / 16) * 4; t++)
        o << ::to_v64bfp16ebs8(bf_acc(s + t * 64));
}

static __attribute__((noinline)) void qk_bfp(bf16 *__restrict pS, const uint8_t *__restrict qb, const uint8_t *__restrict kb) {
    for (int zp = 0; zp < lq / 16; zp++) {
        aie::accum<accfloat, 64> c00 = aie::zeros<accfloat, 64>(), c01 = c00, c10 = c00, c11 = c00;
        aie::block_vector_input_buffer_stream<bfp16ebs8, 64> qs((const bfp16ebs8 *)(qb + zp * (dh / 8) * 2 * BFP_TILE));
        aie::block_vector_input_buffer_stream<bfp16ebs8, 64> ks((const bfp16ebs8 *)kb);
        for (int i = 0; i < dh / 8; i++) {
            auto a0 = qs.pop(); auto a1 = qs.pop();
            auto b0 = ks.pop(); auto b1 = ks.pop();
            c00 = mac_8x8_8x8T(a0, b0, c00); c01 = mac_8x8_8x8T(a0, b1, c01);
            c10 = mac_8x8_8x8T(a1, b0, c10); c11 = mac_8x8_8x8T(a1, b1, c11);
        }
        auto mout0 = aie::interleave_zip(c00.template to_vector<bf16>(), c01.template to_vector<bf16>(), 8);
        auto mout1 = aie::interleave_zip(c10.template to_vector<bf16>(), c11.template to_vector<bf16>(), 8);
        bf16 *p1 = pS + (2 * zp) * 2 * 64;
        bf16 *p2 = p1 + 2 * 64;
        aie::store_v(p1,      aie::mul(mout0.first,  (bf16)scale).template to_vector<bf16>(0));
        aie::store_v(p1 + 64, aie::mul(mout0.second, (bf16)scale).template to_vector<bf16>(0));
        aie::store_v(p2,      aie::mul(mout1.first,  (bf16)scale).template to_vector<bf16>(0));
        aie::store_v(p2 + 64, aie::mul(mout1.second, (bf16)scale).template to_vector<bf16>(0));
    }
}

// y[16 rows of group g][dh] += S tiles (4, bfp16) x V block (bfp16, [j][kb])
static __attribute__((noinline)) void fv_bfp(float *__restrict pY, const uint8_t *__restrict sb, const uint8_t *__restrict vb) {
    aie::block_vector_input_buffer_stream<bfp16ebs8, 64> ss((const bfp16ebs8 *)sb);
    auto s0 = ss.pop(); auto s1 = ss.pop(); auto s2 = ss.pop(); auto s3 = ss.pop();
    aie::block_vector_input_buffer_stream<bfp16ebs8, 64> vs((const bfp16ebs8 *)vb);
    float *__restrict pY1 = pY;
    float *__restrict pY2 = pY + (dh / 8) * 64;
    for (int j = 0; j < dh / 8; j += 2) {
        auto v00 = vs.pop(); auto v01 = vs.pop(); auto v10 = vs.pop(); auto v11 = vs.pop();
        aie::accum<accfloat, 64> y00, y01, y10, y11;
        y00.from_vector(aie::load_v<64>(pY1)); y01.from_vector(aie::load_v<64>(pY1 + 64));
        y10.from_vector(aie::load_v<64>(pY2)); y11.from_vector(aie::load_v<64>(pY2 + 64));
        y00 = mac_8x8_8x8T(s0, v00, y00); y01 = mac_8x8_8x8T(s0, v10, y01);
        y10 = mac_8x8_8x8T(s2, v00, y10); y11 = mac_8x8_8x8T(s2, v10, y11);
        y00 = mac_8x8_8x8T(s1, v01, y00); y01 = mac_8x8_8x8T(s1, v11, y01);
        y10 = mac_8x8_8x8T(s3, v01, y10); y11 = mac_8x8_8x8T(s3, v11, y11);
        aie::store_v(pY1, y00.template to_vector<float>()); aie::store_v(pY1 + 64, y01.template to_vector<float>());
        aie::store_v(pY2, y10.template to_vector<float>()); aie::store_v(pY2 + 64, y11.template to_vector<float>());
        pY1 += 128; pY2 += 128;
    }
}

#endif