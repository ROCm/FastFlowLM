// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#include "lut_based_ops.h"
#include "aie_kernel_utils.h"
#include "aie_array_layout.h"
#include "cl_attn.h"

#if ATTN_IMPL != ATTN_IMPL_1x8x1
#error "cl_attn_kv.cc follows the decode's ATTN_IMPL_1x8x1 attn_kv.cc"
#endif
static_assert(KV_HEADS_PER_CU == 1, "one KV head per CU");

typedef float y_acc_dtype;

constexpr int o_prod_lock = 0;
constexpr int o_cons_lock = 1;
constexpr int v_prod_lock = 2;
constexpr int v_cons_lock = 3;
constexpr int s_prod_lock = 4;
constexpr int s_cons_lock = 5;

AIE_PERSIST_ZERO bool is_sv_ping = false;

// calculate_l, attn_fv, passThrough_aie, zero_v_tail: the decode's attn_kv.cc bodies, unchanged.
void calculate_l(bf16 *__restrict pS, float *__restrict c, float *__restrict l) {
    using MMUL = aie::mmul<GQA_R, GQA_S, GQA_T, bf16, bf16, accfloat>;
    bf16 *__restrict pS1 = pS;

    aie::vector<bf16, 64> S_up = aie::load_v<64>(pS1);
    pS1 += 64;
    aie::vector<bf16, 64> S_down = aie::load_v<64>(pS1);
    pS1 += 64;

    aie::vector<bf16, 32> S10 = aie::filter_even(S_up, 8);
    aie::vector<bf16, 32> S11 = aie::filter_odd(S_up, 8);
    aie::vector<bf16, 32> S20 = aie::filter_even(S_down, 8);
    aie::vector<bf16, 32> S21 = aie::filter_odd(S_down, 8);

    aie::vector<bf16, MMUL::size_A> S0 = aie::concat(S10, S20);
    aie::vector<bf16, MMUL::size_A> S1 = aie::concat(S11, S21);
    aie::vector<bf16, MMUL::size_B> ones = aie::broadcast<bf16, MMUL::size_B>(1);

    aie::vector<bf16, MMUL::size_C> acc_C00 = aie::zeros<bf16, MMUL::size_C>();

    MMUL C00(acc_C00);

    C00.mac(S0, ones);
    C00.mac(S1, ones);

    aie::vector<float, MMUL::size_C> sumf = C00.template to_vector<float>();
    auto sum03 = aie::filter_even(sumf, 4);
    auto sum02 = aie::filter_even(sum03, 2);
    auto sum01 = aie::filter_even(sum02, 1);
    auto sum00 = aie::concat(sum01, sum01);
    aie::accum<accfloat, 16> sum;
    sum.from_vector(sum00);

    aie::vector<float, 8> c_float32 = aie::load_v<8>(c);
    aie::vector<float, 16> c_in = aie::concat(c_float32, c_float32);

    aie::vector<float, 8> l_float32 = aie::load_v<8>(l);
    aie::vector<float, 16> l_in = aie::concat(l_float32, l_float32);

    aie::accum<accfloat, 16> l_out;
    l_out = mac_elem_16_accuracy_safe(l_in, c_in, sum, 0, 0, 0);
    aie::store_v(l, l_out.template to_vector<float>());
}

template <unsigned colQ, unsigned r, unsigned s, unsigned t, bool C1 = false>
void attn_fv(bf16 *__restrict pS, bf16 *__restrict pV, y_acc_dtype *__restrict pY, float *__restrict c) {

    using MMUL = aie::mmul<r, s, t, bf16, bf16, accfloat>;

    y_acc_dtype *__restrict pY1 = pY;
    bf16 *__restrict pS1 = pS;

    aie::vector<bf16, 64> S_up = aie::load_v<64>(pS1);
    pS1 += 64;
    aie::vector<bf16, 64> S_down = aie::load_v<64>(pS1);
    pS1 += 64;

    aie::vector<bf16, 32> S10 = aie::filter_even(S_up, 8);
    aie::vector<bf16, 32> S11 = aie::filter_odd(S_up, 8);
    aie::vector<bf16, 32> S20 = aie::filter_even(S_down, 8);
    aie::vector<bf16, 32> S21 = aie::filter_odd(S_down, 8);

    aie::vector<bf16, MMUL::size_A> S0 = aie::concat(S10, S20);
    aie::vector<bf16, MMUL::size_A> S1 = aie::concat(S11, S21);

    aie::vector<y_acc_dtype, 8> c0 = aie::broadcast<float, 8>(c[0]);
    aie::vector<y_acc_dtype, 8> c1 = aie::broadcast<float, 8>(c[1]);
    aie::vector<y_acc_dtype, 8> c2 = aie::broadcast<float, 8>(c[2]);
    aie::vector<y_acc_dtype, 8> c3 = aie::broadcast<float, 8>(c[3]);
    aie::vector<y_acc_dtype, 8> c4 = aie::broadcast<float, 8>(c[4]);
    aie::vector<y_acc_dtype, 8> c5 = aie::broadcast<float, 8>(c[5]);
    aie::vector<y_acc_dtype, 8> c6 = aie::broadcast<float, 8>(c[6]);
    aie::vector<y_acc_dtype, 8> c7 = aie::broadcast<float, 8>(c[7]);
    aie::vector<y_acc_dtype, 64> CORRECT = aie::concat(c0, c1, c2, c3, c4, c5, c6, c7);

    bf16 *__restrict pV1 = pV;

    AIE_PREPARE_FOR_PIPELINING AIE_LOOP_RANGE(2)
	for (unsigned j = 0; j < colQ; j += 4) {
        bf16 *__restrict pV01 = pV1 + (j + 0) * MMUL::size_B;
        bf16 *__restrict pV02 = pV1 + (j + 1) * MMUL::size_B;
        bf16 *__restrict pV03 = pV1 + (j + 2) * MMUL::size_B;
        bf16 *__restrict pV04 = pV1 + (j + 3) * MMUL::size_B;

        aie::vector<bf16, MMUL::size_B> V00 = aie::load_v<MMUL::size_B>(pV01);
        pV01 += MMUL::size_B * colQ;
        aie::vector<bf16, MMUL::size_B> V01 = aie::load_v<MMUL::size_B>(pV02);
        pV02 += MMUL::size_B * colQ;
        aie::vector<bf16, MMUL::size_B> V02 = aie::load_v<MMUL::size_B>(pV03);
        pV03 += MMUL::size_B * colQ;
        aie::vector<bf16, MMUL::size_B> V03 = aie::load_v<MMUL::size_B>(pV04);
        pV04 += MMUL::size_B * colQ;

        aie::vector<y_acc_dtype, MMUL::size_C> acc_y00 = aie::load_v<MMUL::size_C>(pY1);
        aie::vector<y_acc_dtype, MMUL::size_C> acc_y01 = aie::load_v<MMUL::size_C>(pY1 + MMUL::size_C);
        aie::vector<y_acc_dtype, MMUL::size_C> acc_y02 = aie::load_v<MMUL::size_C>(pY1 + MMUL::size_C * 2);
        aie::vector<y_acc_dtype, MMUL::size_C> acc_y03 = aie::load_v<MMUL::size_C>(pY1 + MMUL::size_C * 3);

        aie::accum<accfloat, MMUL::size_C> ACC_Y00;
        aie::accum<accfloat, MMUL::size_C> ACC_Y01;
        aie::accum<accfloat, MMUL::size_C> ACC_Y02;
        aie::accum<accfloat, MMUL::size_C> ACC_Y03;
        if constexpr (C1) ACC_Y00.from_vector(acc_y00);
        else ACC_Y00 = aie::mul(CORRECT, acc_y00);
        if constexpr (C1) ACC_Y01.from_vector(acc_y01);
        else ACC_Y01 = aie::mul(CORRECT, acc_y01);
        if constexpr (C1) ACC_Y02.from_vector(acc_y02);
        else ACC_Y02 = aie::mul(CORRECT, acc_y02);
        if constexpr (C1) ACC_Y03.from_vector(acc_y03);
        else ACC_Y03 = aie::mul(CORRECT, acc_y03);

        MMUL Y00(ACC_Y00);
        MMUL Y01(ACC_Y01);
        MMUL Y02(ACC_Y02);
        MMUL Y03(ACC_Y03);

        Y00.mac(S0, V00);
        Y01.mac(S0, V01);
        Y02.mac(S0, V02);
        Y03.mac(S0, V03);

        V00 = aie::load_v<MMUL::size_B>(pV01);
        V01 = aie::load_v<MMUL::size_B>(pV02);
        V02 = aie::load_v<MMUL::size_B>(pV03);
        V03 = aie::load_v<MMUL::size_B>(pV04);

        Y00.mac(S1, V00);
        Y01.mac(S1, V01);
        Y02.mac(S1, V02);
        Y03.mac(S1, V03);

        aie::store_v(pY1, Y00.template to_vector<y_acc_dtype>());
        pY1 += MMUL::size_C;
        aie::store_v(pY1, Y01.template to_vector<y_acc_dtype>());
        pY1 += MMUL::size_C;
        aie::store_v(pY1, Y02.template to_vector<y_acc_dtype>());
        pY1 += MMUL::size_C;
        aie::store_v(pY1, Y03.template to_vector<y_acc_dtype>());
        pY1 += MMUL::size_C;
    }

}

/// attn_fv for the lanes in `lanes` only (bit l = lane l of the group); the other lanes of y keep their value.
/// Per lane the ops are attn_fv's: y = c y, then + S0.V0, then + S1.V1.
template <bool C1 = false>
void attn_fv_lanes(bf16 *__restrict pS, bf16 *__restrict pV, y_acc_dtype *__restrict pY, float *__restrict c,
                   unsigned lanes) {
    using MMUL = aie::mmul<GQA_R, GQA_S, GQA_T, bf16, bf16, accfloat>;
    constexpr unsigned colQ = DH / 8;

    aie::vector<bf16, 64> S_up = aie::load_v<64>(pS);
    aie::vector<bf16, 64> S_down = aie::load_v<64>(pS + 64);
    aie::vector<bf16, 32> S10 = aie::filter_even(S_up, 8);
    aie::vector<bf16, 32> S11 = aie::filter_odd(S_up, 8);
    aie::vector<bf16, 32> S20 = aie::filter_even(S_down, 8);
    aie::vector<bf16, 32> S21 = aie::filter_odd(S_down, 8);
    aie::vector<bf16, MMUL::size_A> S0 = aie::concat(S10, S20);
    aie::vector<bf16, MMUL::size_A> S1 = aie::concat(S11, S21);

    aie::vector<y_acc_dtype, 8> c0 = aie::broadcast<float, 8>(c[0]);
    aie::vector<y_acc_dtype, 8> c1 = aie::broadcast<float, 8>(c[1]);
    aie::vector<y_acc_dtype, 8> c2 = aie::broadcast<float, 8>(c[2]);
    aie::vector<y_acc_dtype, 8> c3 = aie::broadcast<float, 8>(c[3]);
    aie::vector<y_acc_dtype, 8> c4 = aie::broadcast<float, 8>(c[4]);
    aie::vector<y_acc_dtype, 8> c5 = aie::broadcast<float, 8>(c[5]);
    aie::vector<y_acc_dtype, 8> c6 = aie::broadcast<float, 8>(c[6]);
    aie::vector<y_acc_dtype, 8> c7 = aie::broadcast<float, 8>(c[7]);
    aie::vector<y_acc_dtype, 64> CORRECT = aie::concat(c0, c1, c2, c3, c4, c5, c6, c7);

    uint64_t bits = 0;
    for (int l = 0; l < 8; l++) {
        if (lanes & (1u << l)) bits |= (uint64_t)0xFF << (8 * l);
    }
    aie::mask<64> keep_new = aie::mask<64>::from_uint64(bits);

    for (unsigned j = 0; j < colQ; j++) {
        aie::vector<bf16, MMUL::size_B> V0 = aie::load_v<MMUL::size_B>(pV + j * MMUL::size_B);
        aie::vector<bf16, MMUL::size_B> V1 = aie::load_v<MMUL::size_B>(pV + (j + colQ) * MMUL::size_B);
        aie::vector<y_acc_dtype, MMUL::size_C> y_old = aie::load_v<MMUL::size_C>(pY + j * MMUL::size_C);
        aie::accum<accfloat, MMUL::size_C> ACC_Y;
        if constexpr (C1) ACC_Y.from_vector(y_old);
        else ACC_Y = aie::mul(CORRECT, y_old);
        MMUL Y(ACC_Y);
        Y.mac(S0, V0);
        Y.mac(S1, V1);
        aie::vector<y_acc_dtype, MMUL::size_C> y_new = Y.template to_vector<y_acc_dtype>();
        aie::store_v(pY + j * MMUL::size_C, aie::select(y_old, y_new, keep_new));
    }
}

template <typename T_in, typename T_out, int N>
void passThrough_aie(T_in *restrict in0, T_out *restrict out) {

    const int vec_factor = 16;

    aie::vector<T_out, vec_factor> Out;

    const int F = N / vec_factor;
    for (int i = 0; i < F; i++) AIE_LOOP_FLATTEN {
            aie::accum<accfloat, vec_factor> c_acc_in;
            c_acc_in.from_vector(aie::load_v<vec_factor>(in0));
            aie::store_v(out, c_acc_in.template to_vector<T_out>());
            in0 += vec_factor;
            out += vec_factor;
        }
}

void zero_v_tail(bf16 *__restrict pV, int valid) {
    const aie::vector<bf16, 8> zero8 = aie::zeros<bf16, 8>();
    for (int key = valid; key < 16; key++) {
        bf16 *row = pV + (key >> 3) * (DH * 8) + (key & 7) * 8;
        for (int b = 0; b < DH / 8; b++) {
            aie::store_v(row + b * 64, zero8);
        }
    }
}

/// The decode's scale_div_aie for one group, storing lane l only when its row ends now, to o[row][head][DH].
void scale_div_lanes(bf16 *a, bf16 *o, float *l, int lane0, unsigned lanes) {
    constexpr int vec_factor = 64;
    bf16 *pA1 = a;
    bf16 l00 = (bf16)getInvBf16(l[0]);
    aie::vector<bf16, 8> L0 = aie::broadcast<bf16, 8>(l00);
    bf16 l01 = (bf16)getInvBf16(l[1]);
    aie::vector<bf16, 8> L1 = aie::broadcast<bf16, 8>(l01);
    bf16 l02 = (bf16)getInvBf16(l[2]);
    aie::vector<bf16, 8> L2 = aie::broadcast<bf16, 8>(l02);
    bf16 l03 = (bf16)getInvBf16(l[3]);
    aie::vector<bf16, 8> L3 = aie::broadcast<bf16, 8>(l03);
    bf16 l04 = (bf16)getInvBf16(l[4]);
    aie::vector<bf16, 8> L4 = aie::broadcast<bf16, 8>(l04);
    bf16 l05 = (bf16)getInvBf16(l[5]);
    aie::vector<bf16, 8> L5 = aie::broadcast<bf16, 8>(l05);
    bf16 l06 = (bf16)getInvBf16(l[6]);
    aie::vector<bf16, 8> L6 = aie::broadcast<bf16, 8>(l06);
    bf16 l07 = (bf16)getInvBf16(l[7]);
    aie::vector<bf16, 8> L7 = aie::broadcast<bf16, 8>(l07);
    auto L = aie::concat(L0, L1, L2, L3, L4, L5, L6, L7);

    for (int d = 0; d < DH / 8; d++) {
        aie::vector<bf16, vec_factor> A0 = aie::load_v<vec_factor>(pA1);
        aie::accum<accfloat, vec_factor> AL = aie::mul(A0, L);
        aie::vector<bf16, vec_factor> AL_bf16 = AL.template to_vector<bf16>();
        alignas(aie::vector_decl_align) bf16 al_buf[vec_factor];
        aie::store_v(al_buf, AL_bf16);
        for (int h = 0; h < 8; h++) {
            if (lanes & (1u << h)) {
                const int lane = lane0 + h;
                aie::store_v(o + lane * DH + d * 8, aie::load_v<8>(al_buf + h * 8));
            }
        }
        pA1 += vec_factor;
    }
}

/// Lanes (bit l = lane l) of group g that belong to rows in `rows` (bit t = row t).
inline unsigned group_lanes(int g, unsigned rows) {
    unsigned lanes = 0;
    for (int l = 0; l < 8; l++) {
        const int lane = g * 8 + l;
        if (lane < ATT_LANES && (rows & (1u << att_lane_row(lane)))) lanes |= 1u << l;
    }
    return lanes;
}

alignas(aie::vector_decl_align) static float l_all[ATT_GROUPS * 16];

#ifndef CL_ATTN_C1
#define CL_ATTN_C1 0
#endif

/// True when all 8 corrections of a group are exactly 1.0f (no lane's running max moved).
#if CL_ATTN_PROF
static uint32_t prof_fv = 0;
static uint32_t prof_c1 = 0;
#endif

inline bool all_c_one(const float *c) {
#if CL_ATTN_C1
    const int *bits = (const int *)c;
    bool one = true;
    for (int l = 0; l < 8; l++) one &= bits[l] == 0x3F800000;
#if CL_ATTN_PROF
    prof_fv++;
    prof_c1 += one;
#endif
    return one;
#else
    return false;
#endif
}

inline void fv_group(bf16 *s, bf16 *v, y_acc_dtype *y, float *c) {
    if (all_c_one(c)) attn_fv<DH / 8, GQA_R, GQA_S, GQA_T, true>(s, v, y, c);
    else attn_fv<DH / 8, GQA_R, GQA_S, GQA_T>(s, v, y, c);
}

inline void fv_group_lanes(bf16 *s, bf16 *v, y_acc_dtype *y, float *c, unsigned lanes) {
    if (all_c_one(c)) attn_fv_lanes<true>(s, v, y, c, lanes);
    else attn_fv_lanes(s, v, y, c, lanes);
}

#if CL_ATTN_FAST_KV
/// V chunk [half][DH/8][8 keys][8 dims] -> bfp16 B tiles [DH/8][half] (the emulation's transpose, then mul by 1).
void convert_v(bfp_tiles vb, const bf16 *__restrict v) {
    AIE_PREPARE_FOR_PIPELINING
    for (int b = 0; b < ATT_DB; b++) {
        vb.put(2 * b, bfp_bt(aie::transpose(aie::load_v<64>(v + b * 64), 8, 8)));
        vb.put(2 * b + 1, bfp_bt(aie::transpose(aie::load_v<64>(v + (b + ATT_DB) * 64), 8, 8)));
    }
}

/// p of each group -> the A tiles attn_fv and calculate_l build (keys 0-7, keys 8-15), as bfp16.
void convert_s(bfp_tiles sa, const bf16 *__restrict s) {
    for (int g = 0; g < ATT_GROUPS; g++) {
        aie::vector<bf16, 64> S_up = aie::load_v<64>(s + g * 128);
        aie::vector<bf16, 64> S_down = aie::load_v<64>(s + g * 128 + 64);
        aie::vector<bf16, 64> S0 = aie::concat(aie::filter_even(S_up, 8), aie::filter_even(S_down, 8));
        aie::vector<bf16, 64> S1 = aie::concat(aie::filter_odd(S_up, 8), aie::filter_odd(S_down, 8));
        sa.put(2 * g, bfp_a(S0));
        sa.put(2 * g + 1, bfp_a(S1));
    }
}

/// calculate_l with the converted p tiles and the converted all-ones B tile.
void calculate_l_fast(v64bfp16ebs8 s0, v64bfp16ebs8 s1, v64bfp16ebs8 ones, float *__restrict c, float *__restrict l) {
    aie::accum<accfloat, 64> acc(aie::zeros<bf16, 64>());
    acc = bfp_mac(s0, ones, acc);
    acc = bfp_mac(s1, ones, acc);

    aie::vector<float, 64> sumf = acc.template to_vector<float>();
    auto sum03 = aie::filter_even(sumf, 4);
    auto sum02 = aie::filter_even(sum03, 2);
    auto sum01 = aie::filter_even(sum02, 1);
    auto sum00 = aie::concat(sum01, sum01);
    aie::accum<accfloat, 16> sum;
    sum.from_vector(sum00);

    aie::vector<float, 8> c_float32 = aie::load_v<8>(c);
    aie::vector<float, 16> c_in = aie::concat(c_float32, c_float32);

    aie::vector<float, 8> l_float32 = aie::load_v<8>(l);
    aie::vector<float, 16> l_in = aie::concat(l_float32, l_float32);

    aie::accum<accfloat, 16> l_out;
    l_out = mac_elem_16_accuracy_safe(l_in, c_in, sum, 0, 0, 0);
    aie::store_v(l, l_out.template to_vector<float>());
}

/// attn_fv with converted tiles; lanes != 0xFF keeps the other lanes' y unchanged.
void attn_fv_fast(v64bfp16ebs8 s0, v64bfp16ebs8 s1, bfp_tiles vb, y_acc_dtype *__restrict pY, float *__restrict c,
                  unsigned lanes) {
    aie::vector<y_acc_dtype, 8> c0 = aie::broadcast<float, 8>(c[0]);
    aie::vector<y_acc_dtype, 8> c1 = aie::broadcast<float, 8>(c[1]);
    aie::vector<y_acc_dtype, 8> c2 = aie::broadcast<float, 8>(c[2]);
    aie::vector<y_acc_dtype, 8> c3 = aie::broadcast<float, 8>(c[3]);
    aie::vector<y_acc_dtype, 8> c4 = aie::broadcast<float, 8>(c[4]);
    aie::vector<y_acc_dtype, 8> c5 = aie::broadcast<float, 8>(c[5]);
    aie::vector<y_acc_dtype, 8> c6 = aie::broadcast<float, 8>(c[6]);
    aie::vector<y_acc_dtype, 8> c7 = aie::broadcast<float, 8>(c[7]);
    aie::vector<y_acc_dtype, 64> CORRECT = aie::concat(c0, c1, c2, c3, c4, c5, c6, c7);
    if (lanes == 0xFF) {
        AIE_PREPARE_FOR_PIPELINING
        for (int b = 0; b < ATT_DB; b++) {
            aie::vector<y_acc_dtype, 64> y_old = aie::load_v<64>(pY + b * 64);
            aie::accum<accfloat, 64> acc = aie::mul(CORRECT, y_old);
            acc = bfp_mac(s0, vb.get(2 * b), acc);
            acc = bfp_mac(s1, vb.get(2 * b + 1), acc);
            aie::store_v(pY + b * 64, acc.template to_vector<y_acc_dtype>());
        }
        return;
    }
    uint64_t bits = 0;
    for (int l = 0; l < 8; l++) {
        if (lanes & (1u << l)) bits |= (uint64_t)0xFF << (8 * l);
    }
    aie::mask<64> keep_new = aie::mask<64>::from_uint64(bits);
    for (int b = 0; b < ATT_DB; b++) {
        aie::vector<y_acc_dtype, 64> y_old = aie::load_v<64>(pY + b * 64);
        aie::accum<accfloat, 64> acc = aie::mul(CORRECT, y_old);
        acc = bfp_mac(s0, vb.get(2 * b), acc);
        acc = bfp_mac(s1, vb.get(2 * b + 1), acc);
        aie::store_v(pY + b * 64, aie::select(y_old, acc.template to_vector<y_acc_dtype>(), keep_new));
    }
}
#endif

#if CL_ATTN_QKB >= 4
// 0.5B with CL_ATTN_QKB >= 4: the exp part of the qk core's update, moved here (same ops on the same values).
inline aie::vector<bf16, 16> exp_scaled(aie::vector<float, 16> d) {
    aie::vector<bf16, 16> d_bf16 = aie::accum<accfloat, 16>(d).template to_vector<bf16>();
    aie::vector<bf16, 16> scaled = aie::mul(d_bf16, (bf16)ATTN_SCALE).template to_vector<bf16>(0);
    scaled = aie::clamp(scaled, aie::broadcast<bf16, 16>(-87.0f), aie::broadcast<bf16, 16>(88.0f));
    aie::accum<accfloat, 16> e = getExpBf16(scaled);
    return e.template to_vector<bf16>(0);
}

/// p of the 4 heads of every row that has keys in this chunk, then the corrections exp(old max - new max) of all
/// lanes, into the S buffer (where the qk core used to write them).
void kv_softmax(bf16 *s, int p0, int chunk) {
    const float *sc = (const float *)(s + ATT_S_SC);
    const float *mo = (const float *)(s + ATT_S_MO);
    const float *mn = (const float *)(s + ATT_S_MN);
    aie::vector<int, 16> idx;
    for (int i = 0; i < 16; i++) idx[i] = i + 1;
    for (int t = 0; t < ATT_ROWS; t++) {
        const int left = att_row_len(p0, t) - 16 * chunk;
        if (left <= 0) continue;
        aie::mask<16> mask = aie::le(idx, left < 16 ? left : 16);
        const uint64_t b = mask.to_uint32();
        aie::mask<64> mask4 = aie::mask<64>::from_uint64(b | (b << 16) | (b << 32) | (b << 48));
        const int lane = 4 * t;
        aie::vector<float, 64> scores = aie::load_v<64>(sc + lane * 16);
        aie::vector<float, 64> new_m = aie::concat(aie::broadcast<float, 16>(mn[lane]), aie::broadcast<float, 16>(mn[lane + 1]),
                                                   aie::broadcast<float, 16>(mn[lane + 2]), aie::broadcast<float, 16>(mn[lane + 3]));
        aie::vector<bf16, 64> d_bf16 = aie::accum<accfloat, 64>(aie::sub(scores, new_m)).template to_vector<bf16>();
        aie::vector<bf16, 64> scaled = aie::mul(d_bf16, (bf16)ATTN_SCALE).template to_vector<bf16>(0);
        scaled = aie::clamp(scaled, aie::broadcast<bf16, 64>(-87.0f), aie::broadcast<bf16, 64>(88.0f));
        aie::accum<accfloat, 16> a0 = getExpBf16(scaled.template extract<16>(0));
        aie::accum<accfloat, 16> a1 = getExpBf16(scaled.template extract<16>(1));
        aie::accum<accfloat, 16> a2 = getExpBf16(scaled.template extract<16>(2));
        aie::accum<accfloat, 16> a3 = getExpBf16(scaled.template extract<16>(3));
        aie::vector<bf16, 64> e = aie::concat(a0.template to_vector<bf16>(0), a1.template to_vector<bf16>(0),
                                              a2.template to_vector<bf16>(0), a3.template to_vector<bf16>(0));
        aie::store_v(s + (lane / 8) * 128 + (lane % 8) * 16, aie::select((bf16)0, e, mask4));
    }
    float *c = (float *)(s + ATT_S_C);
    for (int i = 0; i < ATT_GROUPS * 8; i += 16) {
        aie::vector<bf16, 16> corr = exp_scaled(aie::sub(aie::load_v<16>(mo + i), aie::load_v<16>(mn + i)));
        aie::accum<accfloat, 16> corr_acc;
        corr_acc.from_vector(corr);
        aie::vector<float, 16> corr_f = corr_acc.template to_vector<float>();
        aie::store_v(c + i, corr_f.template extract<8>(0));
        if (i + 8 < ATT_GROUPS * 8) aie::store_v(c + i + 8, corr_f.template extract<8>(1));
    }
}
#endif

/// One chunk for all groups. Rows ending in this chunk get their own V copy with the rows past their length zeroed
/// (as decode's attn_kv does in its last chunk), then their output is finished.
void kv_chunk(bf16 *s, bf16 *v, bf16 *o, int chunk, int p0, y_acc_dtype *y, bf16 *y_bf16, bf16 *v_tail, bf16 *work) {
    float *c = (float *)(s + ATT_S_C);
    unsigned ending = 0;
    unsigned tail = 0;
    for (int t = 0; t < ATT_ROWS; t++) {
        const int left = att_row_len(p0, t) - 16 * chunk;
        if (left > 0 && left <= 16) {
            ending |= 1u << t;
            if (left < 16) tail |= 1u << t;
        }
    }
#if CL_ATTN_QKB >= 4
    kv_softmax(s, p0, chunk);
#endif
#if CL_ATTN_FAST_KV
    v64int8 *wm = (v64int8 *)work;
    v8int8 *we = (v8int8 *)(wm + 4 * ATT_DB + 2 * ATT_GROUPS + 1);
    bfp_tiles vb{wm, we};
    bfp_tiles vt{wm + 2 * ATT_DB, we + 2 * ATT_DB};
    bfp_tiles sa{wm + 4 * ATT_DB, we + 4 * ATT_DB};
    bfp_tiles one{wm + 4 * ATT_DB + 2 * ATT_GROUPS, we + 4 * ATT_DB + 2 * ATT_GROUPS};
    convert_s(sa, s);
    convert_v(vb, v);
    for (int g = 0; g < ATT_GROUPS; g++) {
        calculate_l_fast(sa.get(2 * g), sa.get(2 * g + 1), one.get(0), c + g * 8, l_all + g * 16);
    }
    if (tail == 0) {
        for (int g = 0; g < ATT_GROUPS; g++) {
            attn_fv_fast(sa.get(2 * g), sa.get(2 * g + 1), vb, y + g * 8 * DH, c + g * 8, 0xFF);
        }
    } else {
        for (int g = 0; g < ATT_GROUPS; g++) {
            const unsigned lanes = group_lanes(g, ~tail);
            if (lanes) attn_fv_fast(sa.get(2 * g), sa.get(2 * g + 1), vb, y + g * 8 * DH, c + g * 8, lanes);
        }
        for (int t = 0; t < ATT_ROWS; t++) {
            if (!(tail & (1u << t))) continue;
            for (int i = 0; i < 16 * DH; i += 64) aie::store_v(v_tail + i, aie::load_v<64>(v + i));
            zero_v_tail(v_tail, att_row_len(p0, t) - 16 * chunk);
            convert_v(vt, v_tail);
            for (int g = 0; g < ATT_GROUPS; g++) {
                const unsigned lanes = group_lanes(g, 1u << t);
                if (lanes) attn_fv_fast(sa.get(2 * g), sa.get(2 * g + 1), vt, y + g * 8 * DH, c + g * 8, lanes);
            }
        }
    }
#else
    for (int g = 0; g < ATT_GROUPS; g++) {
        calculate_l(s + g * 128, c + g * 8, l_all + g * 16);
    }
    if (tail == 0) {
        for (int g = 0; g < ATT_GROUPS; g++) {
            fv_group(s + g * 128, v, y + g * 8 * DH, c + g * 8);
        }
    } else {
        const unsigned plain_rows = ~tail;
        for (int g = 0; g < ATT_GROUPS; g++) {
            const unsigned lanes = group_lanes(g, plain_rows);
            if (lanes) fv_group_lanes(s + g * 128, v, y + g * 8 * DH, c + g * 8, lanes);
        }
        for (int t = 0; t < ATT_ROWS; t++) {
            if (!(tail & (1u << t))) continue;
            for (int i = 0; i < 16 * DH; i += 64) aie::store_v(v_tail + i, aie::load_v<64>(v + i));
            zero_v_tail(v_tail, att_row_len(p0, t) - 16 * chunk);
            for (int g = 0; g < ATT_GROUPS; g++) {
                const unsigned lanes = group_lanes(g, 1u << t);
                if (lanes) fv_group_lanes(s + g * 128, v_tail, y + g * 8 * DH, c + g * 8, lanes);
            }
        }
    }
#endif
    if (ending) {
        for (int g = 0; g < ATT_GROUPS; g++) {
            const unsigned lanes = group_lanes(g, ending);
            if (!lanes) continue;
            passThrough_aie<y_acc_dtype, bf16, 8 * DH>(y + g * 8 * DH, y_bf16);
            scale_div_lanes(y_bf16, o, l_all + g * 16, g * 8, lanes);
        }
    }
}

extern "C" {

/// One check pass for one KV head. o = [row][head][DH] for the 9 rows.
/// y [group][DH/8][8 lanes][8] float, y_bf16 one group of y as bf16, v_tail one V chunk, work (CL_ATTN_FAST: bfp16
/// tiles): work buffers.
void cl_attn_kv(bf16 *__restrict s_ping, bf16 *__restrict s_pong, bf16 *__restrict v_ping,
                bf16 *__restrict v_pong, bf16 *__restrict o, float *__restrict y, bf16 *__restrict y_bf16,
                bf16 *__restrict v_tail, bf16 *__restrict work) {
    _lock_acquire(o_prod_lock);
#if CL_ATTN_FAST_KV
    {
        constexpr int n_tiles = 4 * ATT_DB + 2 * ATT_GROUPS + 1;
        static_assert(n_tiles * 72 <= 8 * DH * 2 * 4, "bfp16 tiles must fit the work buffer");
        v64int8 *wm = (v64int8 *)work;
        v8int8 *we = (v8int8 *)(wm + n_tiles);
        bfp_tiles one{wm + n_tiles - 1, we + n_tiles - 1};
        one.put(0, bfp_bt(aie::broadcast<bf16, 64>(1)));
    }
#endif
    zero_vectorized<y_acc_dtype, ATT_GROUPS * 8 * DH>(y);
    for (int i = 0; i < ATT_GROUPS * 16; i += 16) aie::store_v(l_all + i, aie::zeros<float, 16>());
    int p0 = 0;
    int chunks = 1;
    AIE_LOCK_LOOP_CTR j = 0;
#if CL_ATTN_PROF
    prof_fv = 0;
    prof_c1 = 0;
    uint32_t qk_wait = 0, qk_comp = 0, qk_mm = 0, qk_up = 0;
    uint32_t prof_t = 0, prof_wait = 0, prof_comp = 0;
#endif
    do {
        _down_lock_acquire(s_cons_lock);
        _lock_acquire(v_cons_lock);
#if CL_ATTN_PROF
        if (j == 0) prof_t = prof_now();
#endif
        PROF_WAIT_DONE
        is_sv_ping = !is_sv_ping;
        bf16 *s = is_sv_ping ? s_ping : s_pong;
        bf16 *v = is_sv_ping ? v_ping : v_pong;
        const int chunk = j;
        if (chunk == 0) {
            p0 = ((int *)(s + ATT_S_INFO))[0];
            chunks = att_chunks(att_row_len(p0, ATT_ROWS - 1));
        }
        kv_chunk(s, v, o, chunk, p0, y, y_bf16, v_tail, work);
        PROF_COMP_DONE
#if CL_ATTN_PROF
        if (chunk + 1 == chunks) {
            qk_wait = ((uint32_t *)(s + ATT_S_INFO))[1];
            qk_comp = ((uint32_t *)(s + ATT_S_INFO))[2];
            qk_mm = ((uint32_t *)(s + ATT_S_INFO))[3];
            qk_up = ((uint32_t *)(s + ATT_S_INFO))[4];
        }
#endif
        _down_lock_release(s_prod_lock);
        _lock_release(v_prod_lock);
        j = chunk + 1;
    } while (j < chunks);
#if CL_ATTN_PROF
    uint32_t *out = (uint32_t *)o;
    out[0] = qk_wait;
    out[1] = qk_comp;
    out[2] = prof_wait;
    out[3] = prof_comp;
    out[4] = prof_c1;
    out[5] = prof_fv;
    out[6] = chunks;
    out[7] = 0x12345678;
    out[8] = qk_mm;
    out[9] = qk_up;
#endif
    _lock_release(o_cons_lock);
}

}
