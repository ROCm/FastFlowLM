// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <type_traits>

#include <aie_api/aie.hpp>
#include "model_spec.h"
#include "aie_kernel_utils.h"
#include "aie_array_layout.h"
#include "bf16_limb_math.hpp"

constexpr int CT_S_IN_prod_lock = 0;
constexpr int CT_S_IN_con_lock = 1;

constexpr int CT_Q_prod_lock = 2;
constexpr int CT_Q_con_lock = 3;

constexpr int CT_K_prod_lock = 4;
constexpr int CT_K_con_lock = 5;

constexpr int CT_V_prod_lock = 6;
constexpr int CT_V_con_lock = 7;

constexpr int CT_S_O_out_prod_lock = 8;

constexpr int CT_S_O_out_con_lock = 11;

template<typename T>
T* determine_ping_pong_buffer(
    T* ping_buffer, T* pong_buffer,
    int* ping_pong_flag
){
    if(*ping_pong_flag == 0){
        *ping_pong_flag=1;
        return ping_buffer;
    }
    else{
        *ping_pong_flag=0;
        return pong_buffer;
    }

}

    //TODO: for now
    constexpr int dK = L_Q_HEAD_DIM;
    constexpr int dV = L_V_HEAD_DIM;
    constexpr int dQ = L_Q_HEAD_DIM;
    constexpr int V_chunk = dV / 4;

#if defined(DELTA_CHUNKED)
// ---------------------------------------------------------------------------
// Chunked form of the L_TOKENS-step recurrence (only o leaves the core, so the
// intermediate states are never needed). With D[t][i] = alpha_{i+1}..alpha_t
// (D[t][t] = 1) and g_t = alpha_0..alpha_t, the states unroll to
//     S_t = g_t S0 + sum_{i<=t} D[t][i] u_i k_i^T
// which gives, per head chunk,
//     u_t = beta_t v_t - beta_t g_t S0 k_t - sum_{i<t} beta_t D[t][i] (k_t.k_i) u_i
//     o_t = g_t S0 q_t + sum_{i<=t} D[t][i] (k_i.q_t) u_i
// S0 is read once for all 2 L products instead of 3 L full passes over S.
// ---------------------------------------------------------------------------
#ifndef DELTA_TG
#define DELTA_TG 4   // tokens per pass over S0: 2 accumulators each
#endif
// Step 3 with the Gram dots batched up front, coefficient limbs split once per
// token, and every o_t deferred until the u_t are known (two tokens per pass).
// Qwen3.5-4B only for now; 0 restores the per-pair form.
#ifndef DELTA_STEP3_V2
#if MODEL_TYPE == QWEN3_5_4B || MODEL_TYPE == QWEN3_5_9B
#define DELTA_STEP3_V2 1
#else
#define DELTA_STEP3_V2 0
#endif
#endif
// The batched Gram's 8 sums share one add tree (1) or keep dot_bf16 (0).
#ifndef DELTA_GRAM_TREE
#define DELTA_GRAM_TREE 1
#endif
namespace chunked {
constexpr int L = L_TOKENS;
constexpr int VL = 32;
constexpr int R_S0 = 15;  // coefficient-row lane of the S0 term
static_assert(V_chunk == VL, "one 32-lane vector per head chunk");
static_assert(L <= R_S0, "token lanes 0..L-1 must stay below the S0 lane");
static_assert(L % DELTA_TG == 0, "DELTA_TG must divide L_TOKENS");

// Scratch layout inside S_out_chunk (16 KB, local only since S left the
// stream). Every offset is a multiple of 128 bytes.
constexpr int OFF_K  = 0;                              // L x dK bf16
constexpr int OFF_Q  = OFF_K  + L * dK * 2;            // L x dK bf16
constexpr int OFF_V  = OFF_Q  + L * dK * 2;            // L x VL bf16
constexpr int OFF_AB = OFF_V  + L * VL * 2;            // alpha[0..15], beta[16..31]
constexpr int OFF_SK = OFF_AB + 128;                   // L x VL f32: S0 k_t
constexpr int OFF_SQ = OFF_SK + L * VL * 4;            // L x VL f32: S0 q_t
constexpr int OFF_U  = OFF_SQ + L * VL * 4;            // L x 3 x VL bf16 limbs of u_t
constexpr int OFF_GK = OFF_U + L * 3 * VL * 2;         // L x 16 f32: k_t.k_i, lane R_S0 = 1
constexpr int OFF_GQ = OFF_GK + L * 16 * 4;            // L x 16 f32: k_i.q_t, lane R_S0 = 1
constexpr int OFF_CO = OFF_GQ + L * 16 * 4;            // L x 3 x 16 bf16 limbs of o_t's coefficients
constexpr int OFF_CU = OFF_CO + L * 3 * 16 * 2;        // 3 x 16 bf16 limbs of u_t's coefficients
constexpr int OFF_END = OFF_CU + 128;
static_assert(OFF_END <= V_chunk * dK * 4, "scratch must fit in S_out_chunk");

inline float dot_bf16(const bfloat16* a, const bfloat16* b)
{
    aie::accum<accfloat, VL> acc = aie::mul(aie::load_v<VL>(a), aie::load_v<VL>(b));
    AIE_LOOP_UNROLL_FULL
    for (int s = VL; s < dK; s += VL) {
        acc = aie::mac(acc, aie::load_v<VL>(a + s), aie::load_v<VL>(b + s));
    }
    return aie::reduce_add(acc.template to_vector<float>());
}

inline bf16_limb::limbs3<VL> scalar_limbs(float x)
{
    return bf16_limb::split_f32_3(aie::broadcast<float, VL>(x));
}

#if DELTA_STEP3_V2
// The 8 dots x . K_i (i < L), in lanes 0..7, lane R_S0 = 1, the rest 0. Eight
// independent MAC chains, then one shared even/odd add tree in place of eight
// serial reduce_adds.
static_assert(L == 8, "dots8 reduces exactly L = 8 rows");
inline aie::vector<float, 16> dots8(const bfloat16* x, const bfloat16* K)
{
    static_assert(dK == 4 * VL, "dots8 assumes dK = 4 x VL");
    const aie::vector<bfloat16, VL> x0 = aie::load_v<VL>(x);
    const aie::vector<bfloat16, VL> x1 = aie::load_v<VL>(x + VL);
    const aie::vector<bfloat16, VL> x2 = aie::load_v<VL>(x + 2 * VL);
    const aie::vector<bfloat16, VL> x3 = aie::load_v<VL>(x + 3 * VL);
    aie::vector<float, 16> h[8];
    AIE_LOOP_UNROLL_FULL
    for (int i = 0; i < 8; i++) {
#if DELTA_GRAM_TREE
        const bfloat16* k = K + i * dK;
        aie::accum<accfloat, VL> acc = aie::mul(x0, aie::load_v<VL>(k));
        acc = aie::mac(acc, x1, aie::load_v<VL>(k + VL));
        acc = aie::mac(acc, x2, aie::load_v<VL>(k + 2 * VL));
        acc = aie::mac(acc, x3, aie::load_v<VL>(k + 3 * VL));
        aie::vector<float, VL> v = acc.template to_vector<float>();
        h[i] = aie::add(v.template extract<16>(0), v.template extract<16>(1));
#else
        h[i] = aie::zeros<float, 16>();
        h[i].set(dot_bf16(x, K + i * dK), 0);
#endif
    }
#if DELTA_GRAM_TREE
    aie::vector<float, 16> p[4];
    AIE_LOOP_UNROLL_FULL
    for (int j = 0; j < 4; j++) {
        aie::vector<float, 32> c = aie::concat(h[2 * j], h[2 * j + 1]);
        p[j] = aie::add(aie::filter_even(c, 1), aie::filter_odd(c, 1));
    }
    aie::vector<float, 16> q0, q1, r;
    {
        aie::vector<float, 32> c = aie::concat(p[0], p[1]);
        q0 = aie::add(aie::filter_even(c, 1), aie::filter_odd(c, 1));
        c = aie::concat(p[2], p[3]);
        q1 = aie::add(aie::filter_even(c, 1), aie::filter_odd(c, 1));
        c = aie::concat(q0, q1);
        r = aie::add(aie::filter_even(c, 1), aie::filter_odd(c, 1));
        c = aie::concat(r, aie::zeros<float, 16>());
        r = aie::add(aie::filter_even(c, 1), aie::filter_odd(c, 1));
    }
#else
    aie::vector<float, 16> r = aie::zeros<float, 16>();
    AIE_LOOP_UNROLL_FULL
    for (int i = 0; i < 8; i++) r.set(h[i].get(0), i);
#endif
    r.set(1.0f, R_S0);
    return r;
}

// Lane i of pre-split coefficient limbs (3 x 16 bf16 at p), broadcast.
inline bf16_limb::limbs3<VL> bcast_limbs(const bfloat16* p, int i)
{
    bf16_limb::limbs3<VL> l;
    l.l0 = aie::broadcast<bfloat16, VL>(p[i]);
    l.l1 = aie::broadcast<bfloat16, VL>(p[16 + i]);
    l.l2 = aie::broadcast<bfloat16, VL>(p[32 + i]);
    return l;
}

inline void store_limbs16(bfloat16* p, aie::vector<float, 16> x)
{
    bf16_limb::limbs3<16> l = bf16_limb::split_f32_3(x);
    aie::store_v(p, l.l0);
    aie::store_v(p + 16, l.l1);
    aie::store_v(p + 32, l.l2);
}
#endif

inline bf16_limb::limbs3<VL> load_limbs(const bfloat16* p)
{
    bf16_limb::limbs3<VL> l;
    l.l0 = aie::load_v<VL>(p);
    l.l1 = aie::load_v<VL>(p + VL);
    l.l2 = aie::load_v<VL>(p + 2 * VL);
    return l;
}
} // namespace chunked
#endif

extern "C" {

    // Called once when the core starts, before its loop. The flag buffer is zero only after a new hw_context: when
    // the design is loaded again in the same context (an app switch), it holds another app's data, which started the
    // kernel on pong while the DMA filled ping. The tile has no data memory left for a static.
    void gate_delta_net_pp_reset(int* ping_pong_flag){
        for (int i = 0; i < 16; i++) ping_pong_flag[i] = 0;
    }

    ///TODO: have the lock id sync with python version
    // dq, dk, dv, chunk_size
    //
    // One invocation = one v head, all L_TOKENS steps of the recurrence.
    //
    // The state slice S is 64 KB per head, so streaming it in and out once per
    // *token* would move ~49 MB per layer and leave the cores DMA-bound at
    // roughly 5x the compute time.  Instead S comes in once, stays in
    // S_out_chunk for all 8 steps, and goes out once: 3 MB in + 3 MB out per
    // layer.  The price is that the (k, v, q, alpha, beta) stream has to arrive
    // head-major, which is why it goes through the DDR arena rather than
    // straight from the conv tile.
    //
    // The in-place update is safe.  Step 1 below reads S_src to completion
    // (into intermediate_acc) before step 3 writes anything, and step 3 loads
    // each element before it stores it back at the same address.
    void gate_delta_net_decode_128_128_128_32(
        float * S_in_chunk_ping, float * S_in_chunk_pong,
        float * S_out_chunk,// size of V_chunk x dK  in col-major
        bfloat16* Q_ping, bfloat16* Q_pong, // size of dQ + 2, 2 is padding in this case
        bfloat16* K_ping, bfloat16* K_pong, // size of dK +2, 2 for a scalar of float of alpha
        bfloat16* V_ping, bfloat16* V_pong, // size of dV +2, 2 for a scalar of float of beta
        bfloat16* out_vec, // size of L_TOKENS * V_chunk, token-major

        int chunk_idx, // which chunk of V to process, assume chunk_idx <= dV/V_chunk
        int* ping_pong_flag// size of 16 ints, 0 for ping, 1 for pong
    ){
        constexpr int vec_len = 32;
        static_assert(V_chunk%vec_len == 0, "V_chunk must be divisible by vec_len for this simple implementation");

#if defined(DELTA_CHUNKED)
        using namespace chunked;
        _lock_acquire(CT_S_IN_con_lock, 1);
        const float* S0 = determine_ping_pong_buffer(S_in_chunk_ping, S_in_chunk_pong, &ping_pong_flag[4]);
        _lock_acquire(CT_S_O_out_prod_lock, 1);

        char* scr = (char*)S_out_chunk;
        bfloat16* Kall = (bfloat16*)(scr + OFF_K);
        bfloat16* Qall = (bfloat16*)(scr + OFF_Q);
        bfloat16* Vall = (bfloat16*)(scr + OFF_V);
        float* ab = (float*)(scr + OFF_AB);
        float* SK = (float*)(scr + OFF_SK);
        float* SQ = (float*)(scr + OFF_SQ);
        bfloat16* Ul = (bfloat16*)(scr + OFF_U);

        // 1. Stage the pass's tokens; each ping-pong slot goes back to the DMA
        //    as soon as it is copied, so the stream never waits on the math.
        for (int t = 0; t < L; t++) {
            _lock_acquire(CT_K_con_lock, 1);
            _lock_acquire(CT_V_con_lock, 1);
            _lock_acquire(CT_Q_con_lock, 1);
            bfloat16* Qb = determine_ping_pong_buffer(Q_ping, Q_pong, &ping_pong_flag[1]);
            bfloat16* Kb = determine_ping_pong_buffer(K_ping, K_pong, &ping_pong_flag[2]);
            bfloat16* Vb = determine_ping_pong_buffer(V_ping, V_pong, &ping_pong_flag[3]);
#if !defined(SKIP_DELTA)  // timing experiment: locks only
            AIE_LOOP_UNROLL_FULL
            for (int s = 0; s < dK; s += VL) {
                aie::store_v(Kall + t * dK + s, aie::load_v<VL>(Kb + s));
                aie::store_v(Qall + t * dK + s, aie::load_v<VL>(Qb + s));
            }
            aie::store_v(Vall + t * VL, aie::load_v<VL>(Vb + chunk_idx * V_chunk));
            ab[t] = *(const float*)(Kb + dK);        // alpha rides in K's tail
            ab[16 + t] = *(const float*)(Vb + dV);   // beta in V's
#else
            (void)Qb; (void)Kb; (void)Vb;
#endif
            _lock_release(CT_K_prod_lock, 1);
            _lock_release(CT_V_prod_lock, 1);
            _lock_release(CT_Q_prod_lock, 1);
        }

#if defined(SKIP_DELTA)
        (void)S0; (void)Kall; (void)Qall; (void)Vall; (void)ab; (void)SK; (void)SQ; (void)Ul;
        _lock_release(CT_S_IN_prod_lock, 1);
        _lock_release(CT_S_O_out_con_lock, 1);
        return;
#endif
        // 2. One read of S0 for S0 k_t and S0 q_t, S0 split into 2 bf16 limbs
        //    (~17 bits, as the step-by-step S@K used).
#if !defined(DELTA_S0_SPLIT_PER_PASS)
        // The limbs are the same for every token group, so S0 is split once, in
        // place (column c's 32 floats become l0[32] | l1[32] in the same 128
        // bytes; the slot is this core's until it is released below). The
        // passes then only load, broadcast and MAC: two tokens' k and q per pass
        // keep the four accumulators in registers. Same MACs in the same order
        // per accumulator as the split-per-pass form, so bit-identical.
        bfloat16* S0l = (bfloat16*)S0;
        AIE_PREPARE_FOR_PIPELINING
        AIE_LOOP_RANGE(dK, dK)
        for (int c = 0; c < dK; c++) {
            auto [l0, l1] = bf16_limb::split_f32(aie::load_v<VL>(S0 + c * V_chunk));
            aie::store_v(S0l + c * 2 * VL, l0);
            aie::store_v(S0l + c * 2 * VL + VL, l1);
        }
        for (int g = 0; g < L; g += 2) {
            aie::accum<accfloat, VL> ak0 = aie::zeros<accfloat, VL>(), aq0 = aie::zeros<accfloat, VL>();
            aie::accum<accfloat, VL> ak1 = aie::zeros<accfloat, VL>(), aq1 = aie::zeros<accfloat, VL>();
            const bfloat16* k0 = Kall + g * dK;
            const bfloat16* k1 = k0 + dK;
            const bfloat16* q0 = Qall + g * dK;
            const bfloat16* q1 = q0 + dK;
            const bfloat16* s = S0l;
            AIE_PREPARE_FOR_PIPELINING
            AIE_LOOP_RANGE(dK, dK)
            for (int c = 0; c < dK; c++) {
                aie::vector<bfloat16, VL> l0 = aie::load_v<VL>(s);
                aie::vector<bfloat16, VL> l1 = aie::load_v<VL>(s + VL);
                s += 2 * VL;
                ak0 = bf16_limb::mac_limbs_bf16(ak0, l0, l1, aie::broadcast<bfloat16, VL>(*k0++));
                aq0 = bf16_limb::mac_limbs_bf16(aq0, l0, l1, aie::broadcast<bfloat16, VL>(*q0++));
                ak1 = bf16_limb::mac_limbs_bf16(ak1, l0, l1, aie::broadcast<bfloat16, VL>(*k1++));
                aq1 = bf16_limb::mac_limbs_bf16(aq1, l0, l1, aie::broadcast<bfloat16, VL>(*q1++));
            }
            aie::store_v(SK + g * VL, ak0.template to_vector<float>());
            aie::store_v(SQ + g * VL, aq0.template to_vector<float>());
            aie::store_v(SK + (g + 1) * VL, ak1.template to_vector<float>());
            aie::store_v(SQ + (g + 1) * VL, aq1.template to_vector<float>());
        }
#else
        for (int g = 0; g < L; g += DELTA_TG) {
            aie::accum<accfloat, VL> ak[DELTA_TG], aq[DELTA_TG];
            AIE_LOOP_UNROLL_FULL
            for (int j = 0; j < DELTA_TG; j++) {
                ak[j] = aie::zeros<accfloat, VL>();
                aq[j] = aie::zeros<accfloat, VL>();
            }
            AIE_PREPARE_FOR_PIPELINING
            AIE_LOOP_RANGE(dK, dK)
            for (int c = 0; c < dK; c++) {
                auto [l0, l1] = bf16_limb::split_f32(aie::load_v<VL>(S0 + c * V_chunk));
                AIE_LOOP_UNROLL_FULL
                for (int j = 0; j < DELTA_TG; j++) {
                    aie::vector<bfloat16, VL> kb = aie::broadcast<bfloat16, VL>(Kall[(g + j) * dK + c]);
                    aie::vector<bfloat16, VL> qb = aie::broadcast<bfloat16, VL>(Qall[(g + j) * dK + c]);
                    ak[j] = bf16_limb::mac_limbs_bf16(ak[j], l0, l1, kb);
                    aq[j] = bf16_limb::mac_limbs_bf16(aq[j], l0, l1, qb);
                }
            }
            AIE_LOOP_UNROLL_FULL
            for (int j = 0; j < DELTA_TG; j++) {
                aie::store_v(SK + (g + j) * VL, ak[j].template to_vector<float>());
                aie::store_v(SQ + (g + j) * VL, aq[j].template to_vector<float>());
            }
        }
#endif
        // S0 is done with: hand the slot back for the next head now.
        _lock_release(CT_S_IN_prod_lock, 1);

#if DELTA_STEP3_V2
        // 3. As below, restructured. The Gram rows come first (lanes >= t are
        //    not masked: R is zero there, so cu / co are too). The u_t stay
        //    serial; each o_t only needs the u_i, so they all wait for the last
        //    u and then run two tokens at a time over a fixed i = 0..L-1, the
        //    lanes past t adding exact zeros. Same products in the same order
        //    per accumulator as the per-pair form, up to the Gram's add tree.
        float* GK = (float*)(scr + OFF_GK);
        float* GQ = (float*)(scr + OFF_GQ);
        bfloat16* CO = (bfloat16*)(scr + OFF_CO);
        bfloat16* CU = (bfloat16*)(scr + OFF_CU);
        for (int t = 0; t < L; t++) {
            aie::store_v(GK + t * 16, dots8(Kall + t * dK, Kall));
            aie::store_v(GQ + t * 16, dots8(Qall + t * dK, Kall));
        }
        {
            aie::vector<float, 16> R = aie::zeros<float, 16>();
            R.set(1.0f, R_S0);
            for (int t = 0; t < L; t++) {
                const float alpha = ab[t];
                const float beta = ab[16 + t];
                R = aie::mul(R, alpha).template to_vector<float>();

                aie::vector<float, 16> cu = aie::mul(aie::mul(R, aie::load_v<16>(GK + t * 16)).template to_vector<float>(), beta)
                                                .template to_vector<float>();
                store_limbs16(CU, cu);
                aie::accum<accfloat, VL> u = aie::zeros<accfloat, VL>();
                u = bf16_limb::mac_limbs_bf16(u, scalar_limbs(beta), aie::load_v<VL>(Vall + t * VL));
                u = bf16_limb::msc_limbs3_tri(u, bcast_limbs(CU, R_S0),
                                              bf16_limb::split_f32_3(aie::load_v<VL>(SK + t * VL)));
                for (int i = 0; i < t; i++) {
                    u = bf16_limb::msc_limbs3_tri(u, bcast_limbs(CU, i), load_limbs(Ul + i * 3 * VL));
                }
                bf16_limb::limbs3<VL> ul = bf16_limb::split_f32_3(u.template to_vector<float>());
                aie::store_v(Ul + t * 3 * VL, ul.l0);
                aie::store_v(Ul + t * 3 * VL + VL, ul.l1);
                aie::store_v(Ul + t * 3 * VL + 2 * VL, ul.l2);

                R.set(1.0f, t);
                store_limbs16(CO + t * 3 * 16, aie::mul(R, aie::load_v<16>(GQ + t * 16)).template to_vector<float>());
            }
        }
        for (int t = 0; t < L; t += 2) {
            const bfloat16* c0 = CO + t * 3 * 16;
            const bfloat16* c1 = c0 + 3 * 16;
            aie::accum<accfloat, VL> o0 = aie::zeros<accfloat, VL>();
            aie::accum<accfloat, VL> o1 = aie::zeros<accfloat, VL>();
            o0 = bf16_limb::mac_limbs3_tri(o0, bcast_limbs(c0, R_S0),
                                           bf16_limb::split_f32_3(aie::load_v<VL>(SQ + t * VL)));
            o1 = bf16_limb::mac_limbs3_tri(o1, bcast_limbs(c1, R_S0),
                                           bf16_limb::split_f32_3(aie::load_v<VL>(SQ + (t + 1) * VL)));
            AIE_PREPARE_FOR_PIPELINING
            AIE_LOOP_RANGE(L, L)
            for (int i = 0; i < L; i++) {
                bf16_limb::limbs3<VL> ui = load_limbs(Ul + i * 3 * VL);
                o0 = bf16_limb::mac_limbs3_tri(o0, bcast_limbs(c0, i), ui);
                o1 = bf16_limb::mac_limbs3_tri(o1, bcast_limbs(c1, i), ui);
            }
            aie::store_v(out_vec + t * V_chunk, o0.template to_vector<bfloat16>());
            aie::store_v(out_vec + (t + 1) * V_chunk, o1.template to_vector<bfloat16>());
        }
#else
        // 3. The L x L triangle, fp32-exact through 3-limb MACs. R holds the
        //    decays D[t][i] in lanes i < t and g_t in lane R_S0.
        aie::vector<float, 16> R = aie::zeros<float, 16>();
        R.set(1.0f, R_S0);
        for (int t = 0; t < L; t++) {
            const float alpha = ab[t];
            const float beta = ab[16 + t];
            R = aie::mul(R, alpha).template to_vector<float>();

            // u_t
            aie::vector<float, 16> kk = aie::zeros<float, 16>();
            kk.set(1.0f, R_S0);
            for (int i = 0; i < t; i++) {
                kk.set(dot_bf16(Kall + t * dK, Kall + i * dK), i);
            }
            aie::vector<float, 16> cu = aie::mul(aie::mul(R, kk).template to_vector<float>(), beta)
                                            .template to_vector<float>();
            aie::accum<accfloat, VL> u = aie::zeros<accfloat, VL>();
            u = bf16_limb::mac_limbs_bf16(u, scalar_limbs(beta), aie::load_v<VL>(Vall + t * VL));
            u = bf16_limb::msc_limbs3_tri(u, scalar_limbs(cu.get(R_S0)),
                                          bf16_limb::split_f32_3(aie::load_v<VL>(SK + t * VL)));
            for (int i = 0; i < t; i++) {
                u = bf16_limb::msc_limbs3_tri(u, scalar_limbs(cu.get(i)), load_limbs(Ul + i * 3 * VL));
            }
            {
                bf16_limb::limbs3<VL> ul = bf16_limb::split_f32_3(u.template to_vector<float>());
                aie::store_v(Ul + t * 3 * VL, ul.l0);
                aie::store_v(Ul + t * 3 * VL + VL, ul.l1);
                aie::store_v(Ul + t * 3 * VL + 2 * VL, ul.l2);
            }

            // o_t, with S_t's own update included
            R.set(1.0f, t);
            aie::vector<float, 16> kq = aie::zeros<float, 16>();
            kq.set(1.0f, R_S0);
            for (int i = 0; i <= t; i++) {
                kq.set(dot_bf16(Kall + i * dK, Qall + t * dK), i);
            }
            aie::vector<float, 16> co = aie::mul(R, kq).template to_vector<float>();
            aie::accum<accfloat, VL> o = aie::zeros<accfloat, VL>();
            o = bf16_limb::mac_limbs3_tri(o, scalar_limbs(co.get(R_S0)),
                                          bf16_limb::split_f32_3(aie::load_v<VL>(SQ + t * VL)));
            for (int i = 0; i <= t; i++) {
                o = bf16_limb::mac_limbs3_tri(o, scalar_limbs(co.get(i)), load_limbs(Ul + i * 3 * VL));
            }
            aie::store_v(out_vec + t * V_chunk, o.template to_vector<bfloat16>());
        }
#endif

        _lock_release(CT_S_O_out_con_lock, 1);
        return;
#endif

        // S and the out slot are per head, not per token: acquire once.
        _lock_acquire(CT_S_IN_con_lock, 1);
        float* cur_S_in_buffer = determine_ping_pong_buffer(S_in_chunk_ping, S_in_chunk_pong, &ping_pong_flag[4]);
        _lock_acquire(CT_S_O_out_prod_lock, 1);

        for(int t = 0; t < L_TOKENS; t++){

            _lock_acquire(CT_K_con_lock, 1);
            _lock_acquire(CT_V_con_lock, 1);
            _lock_acquire(CT_Q_con_lock, 1);

            bfloat16* cur_Q_buffer = determine_ping_pong_buffer(Q_ping, Q_pong, &ping_pong_flag[1]);
            bfloat16* cur_K_buffer = determine_ping_pong_buffer(K_ping, K_pong, &ping_pong_flag[2]);
            bfloat16* cur_V_buffer = determine_ping_pong_buffer(V_ping, V_pong, &ping_pong_flag[3]);
            bfloat16* cur_out_buffer = out_vec + t * V_chunk;

            // Only the first step reads the streamed-in state; after that the
            // resident S_out_chunk is both source and destination.
            const float* S_src = (t == 0) ? cur_S_in_buffer : S_out_chunk;

#if !defined(SKIP_DELTA)  // timing experiment: locks only
            float* alpha_ptr = (float*)(cur_K_buffer + dK); // the last 2 bfloat16 is alpha
            float* beta_ptr = (float*)(cur_V_buffer + dV); // the last 2 bfloat16 is beta

            aie::vector<float, vec_len> alpha_vec = aie::broadcast<float, vec_len>(*alpha_ptr);
            aie::vector<float, vec_len> beta_vec = aie::broadcast<float, vec_len>(*beta_ptr);

            aie::accum<accfloat, vec_len> intermediate_acc[V_chunk/vec_len];
            aie::accum<accfloat, vec_len> o_acc[V_chunk/vec_len];
            AIE_PREPARE_FOR_PIPELINING
            AIE_LOOP_UNROLL_FULL
            for(int row_idx = 0; row_idx < V_chunk; row_idx+= vec_len)AIE_LOOP_FLATTEN{
                intermediate_acc[ row_idx/vec_len] = aie::zeros<accfloat, vec_len>();
                o_acc[row_idx/vec_len] = aie::zeros<accfloat, vec_len>();
            }

            // S@K. K is read from a bf16 buffer, so it is exactly representable in
            // bf16; only S is fp32. Splitting S into 2 bf16 limbs lets the MACs run
            // on the native bf16 MMUL datapath instead of the emulated-fp32 path.
            // 2 limbs is enough here: the result feeds u, which is scaled by beta
            // and rounded into a bf16-precision path, so the third limb is discarded
            // downstream anyway.
            aie::accum<accfloat, vec_len> ia_1[V_chunk/vec_len];
            AIE_LOOP_UNROLL_FULL
            for(int r = 0; r < V_chunk; r += vec_len) AIE_LOOP_FLATTEN{
                ia_1[r/vec_len] = aie::zeros<accfloat, vec_len>();
            }
            AIE_PREPARE_FOR_PIPELINING
            AIE_LOOP_RANGE(dK, dK)
            for(int col = 0; col < dK; col++){
                aie::vector<bfloat16, vec_len> k_bf = aie::broadcast<bfloat16, vec_len>(cur_K_buffer[col]);
                AIE_LOOP_UNROLL_FULL
                for(int row = 0; row < V_chunk; row+= vec_len) AIE_LOOP_FLATTEN{
                    aie::vector<float, vec_len> res = aie::load_v<vec_len>(S_src + col*V_chunk + row);
                    // split-accumulator form: one MAC of loop-carried depth per limb
                    bf16_limb::mac_f32_bf16_low(intermediate_acc[row/vec_len], ia_1[row/vec_len], res, k_bf);
                }
            }
            AIE_LOOP_UNROLL_FULL
            for(int r = 0; r < V_chunk; r += vec_len) AIE_LOOP_FLATTEN{
                intermediate_acc[r/vec_len] = bf16_limb::reduce(intermediate_acc[r/vec_len], ia_1[r/vec_len]);
            }

            // now, intermediate_acc has the value of S@K,

            // u = beta*(v - alpha*S@K) is algebraically beta*v - (beta*alpha)*S@K.
            // Written that way, beta*alpha collapses to a single scalar multiply
            // outside the vector unit, and beta*v becomes f32 x bf16 (v is loaded
            // from a bf16 buffer, so it is exact) at 3 MACs instead of a full
            // emulated fp32 multiply. Both scalars are loop-invariant, so their
            // limbs are built once here.
            aie::vector<float, vec_len> beta_alpha_vec =
#if defined(__chess__)
                aie::broadcast<float, vec_len>((*beta_ptr) * (*alpha_ptr));
#else
                aie::broadcast<float, vec_len>(AIE_FMUL(*beta_ptr, *alpha_ptr));  // round like chess
#endif
            const bf16_limb::limbs3<vec_len> beta_l       = bf16_limb::split_f32_3(beta_vec);
            const bf16_limb::limbs3<vec_len> beta_alpha_l = bf16_limb::split_f32_3(beta_alpha_vec);
            AIE_PREPARE_FOR_PIPELINING
            AIE_LOOP_UNROLL_FULL
            for(int row = 0; row < V_chunk; row+= vec_len) AIE_LOOP_FLATTEN{

                aie::vector<bfloat16, vec_len> v_vec = aie::load_v<vec_len>(cur_V_buffer + chunk_idx * V_chunk + row);

                // beta * v : f32 x bf16, 3 MACs, fp32-exact
                aie::accum<accfloat, vec_len> u = aie::zeros<accfloat, vec_len>();
                u = bf16_limb::mac_limbs_bf16(u, beta_l, v_vec);
                // -= (beta*alpha) * S@K : both fp32, 6 MACs via the triangular form
                u = bf16_limb::msc_limbs3_f32_tri(
                        u, beta_alpha_l, intermediate_acc[row/vec_len].template to_vector<float>());
                intermediate_acc[row/vec_len] = u;

            }

            // now: intermediate_acc holds beta * (v - alpha* S@K)

            // K comes from a bf16 buffer, so K*intermediate is f32 x bf16: only the
            // fp32 side (intermediate) is split, into 2 bf16 limbs -> 2 MACs. The
            // limbs are built here, outside the col loop, because that is where the
            // row reduction ends -- the scheduler would hoist the split either way.
            aie::vector<bfloat16, vec_len> inter_l0[V_chunk/vec_len], inter_l1[V_chunk/vec_len];
            AIE_LOOP_UNROLL_FULL
            for(int r = 0; r < V_chunk; r += vec_len) AIE_LOOP_FLATTEN{
                auto l = bf16_limb::split_f32(intermediate_acc[r/vec_len].template to_vector<float>());
                inter_l0[r/vec_len] = l.first;
                inter_l1[r/vec_len] = l.second;
            }
            // alpha is a scalar broadcast, so its limbs are the same for all dK*V_chunk
            // products below. The reason to split explicitly is the product set, not
            // the split itself: aie::mul(S, alpha) issues all 9 cross products into a
            // serial VADD tree, where the triangular form keeps only the 6 that can
            // land above the fp32 mantissa floor, through a MAC chain.
            const bf16_limb::limbs3<vec_len> alpha_l = bf16_limb::split_f32_3(alpha_vec);
            AIE_PREPARE_FOR_PIPELINING
            AIE_LOOP_RANGE(dK, dK)
            for(int col = 0; col < dK; col++ ){
                bfloat16 q_scalar = cur_Q_buffer[col];
                aie::vector<bfloat16, vec_len> k_bf = aie::broadcast<bfloat16, vec_len>(cur_K_buffer[col]);
                AIE_LOOP_UNROLL_FULL
                for(int row = 0; row < V_chunk; row += vec_len) AIE_LOOP_FLATTEN{
                    aie::vector<float, vec_len> S_res = aie::load_v<vec_len>(S_src + col*V_chunk + row);
                    // K is exact in bf16, so u*K is f32 x bf16: 2 MACs, no emulation.
                    aie::accum<accfloat, vec_len> nS = aie::zeros<accfloat, vec_len>();
                    nS = bf16_limb::mac_limbs_bf16(nS, inter_l0[row/vec_len], inter_l1[row/vec_len], k_bf);
                    // alpha * S: 6 MACs, fp32-exact. The decay compounds over the
                    // sequence, so the 3-MAC form is not safe here -- but the 3 terms
                    // this drops are all below 2^-24 of the result, so it loses nothing
                    // the 9-MAC vendor path would have kept.
                    nS = bf16_limb::mac_limbs3_f32_tri(nS, alpha_l, S_res);
                    aie::store_v(S_out_chunk + col*V_chunk + row, nS.template to_vector<float>());
                    o_acc[row/vec_len] = aie::mac(o_acc[row/vec_len], q_scalar, nS.template to_vector<bfloat16>());
                }
            }

            // store o buffer; o = S_t @ Q was accumulated in the loop above
            AIE_PREPARE_FOR_PIPELINING
            AIE_LOOP_UNROLL_FULL
            for(int row_idx = 0; row_idx < V_chunk/vec_len; row_idx ++) AIE_LOOP_FLATTEN{
                aie::store_v(cur_out_buffer + row_idx*vec_len, o_acc[row_idx].template to_vector<bfloat16>());
            }
#else
            (void)S_src; (void)cur_out_buffer;
#endif

            _lock_release(CT_K_prod_lock, 1);
            _lock_release(CT_V_prod_lock, 1);
            _lock_release(CT_Q_prod_lock, 1);
        }

        _lock_release(CT_S_IN_prod_lock, 1);
        _lock_release(CT_S_O_out_con_lock, 1);
    }
} // extern "C"