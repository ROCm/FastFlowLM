// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#include "lut_based_ops.h"
#include "aie_kernel_utils.h"
#include "aie_array_layout.h"
#include "cl_attn.h"

#if ATTN_IMPL != ATTN_IMPL_1x8x1
#error "cl_attn_qk.cc follows the decode's ATTN_IMPL_1x8x1 attn_qk.cc"
#endif

constexpr int q_prod_lock = 0;
constexpr int q_cons_lock = 1;
constexpr int k_prod_lock = 2;
constexpr int k_cons_lock = 3;
constexpr int s_prod_lock = 4;
constexpr int s_cons_lock = 5;

AIE_PERSIST_ZERO bool is_ks_ping = false;

#if !defined(ATTN_QK_NATIVE_BF16)

// update: the decode's attn_qk.cc body, unchanged.
inline aie::vector<bf16, 16> update(bf16* m, float* c, aie::vector<bf16, 16>& out, aie::mask<16>& mask, bool& is_first){
    aie::vector<bf16, 16> masked_vm = aie::select((bf16)(-0x1.FEp127f), out, mask);
    bf16 vm = aie::reduce_max(masked_vm);
    bf16 vmax = aie::max(vm, (bf16) *m);
    aie::vector<bf16, 16> Vecsub = aie::sub(out, vmax);

    constexpr int min_clamp = -87.0f;
    constexpr int max_clamp = 88.0f;
    aie::vector<bf16, 16> min_value = aie::broadcast<bf16, 16>(min_clamp);
    aie::vector<bf16, 16> max_value = aie::broadcast<bf16, 16>(max_clamp);

    aie::vector<bf16, 16> Vec = aie::clamp(Vecsub, min_value, max_value);
    aie::accum<accfloat, 16> Outvec = getExpBf16(Vec);
    Vec = Outvec.template to_vector<bf16>(0);
    Vec = aie::select((bf16)0, Vec, mask);

    bf16 correct = aie::sub((bf16) *m, vmax);
    aie::vector<bf16, 16> correct_vec = aie::broadcast<bf16, 16>(correct);
    correct_vec = aie::clamp(correct_vec, min_value, max_value);
    aie::accum<accfloat, 16> correct_acc = getExpBf16(correct_vec);
    aie::vector<float, 16> correct_float = correct_acc.template to_vector<float>();

    *m = (float)vmax;
    *c = (float)correct_float.get(0);
    return Vec;
}

/// Q.K of one 8-lane group: the decode's 1x8x1 _attn_qk mmul body, then the decode's update for the
/// lanes whose row still has keys in this chunk, each with its own row's key mask.
void qk_lanes(aie::vector<bf16, 64> c00, aie::vector<bf16, 64> c01, bf16 *__restrict pY, bf16 *__restrict m,
              float *__restrict c, int lane0, int chunk, int p0, aie::vector<int, 16> idx);

#if CL_ATTN_PROF
static uint32_t prof_mm = 0;
static uint32_t prof_up = 0;
#endif

void qk_group(bf16 *__restrict pQ, bf16 *__restrict pK, bf16 *__restrict pY, bf16 *__restrict m,
              float *__restrict c, int lane0, int chunk, int p0, aie::vector<int, 16> idx) {
#if CL_ATTN_PROF
    const uint32_t t0 = prof_now();
#endif
    using MMUL = aie::mmul<GQA_R, GQA_S, GQA_T, bf16, bf16, accfloat>;
    constexpr unsigned colQ = DH / 8;

    bf16 *__restrict pK1 = pK;
    bf16 *__restrict pK2 = pK + 1 * MMUL::size_B;
    bf16 *__restrict pQ1 = pQ;
    aie::vector<bf16, MMUL::size_A> A0 = aie::load_v<MMUL::size_A>(pQ1);
    pQ1 += MMUL::size_A;
    aie::vector<bf16, MMUL::size_B> B00 = aie::load_v<MMUL::size_B>(pK1);
    aie::vector<bf16, MMUL::size_B> B0 = aie::transpose(B00, 8, 8);
    pK1 += MMUL::size_B * 2;
    aie::vector<bf16, MMUL::size_B> B01 = aie::load_v<MMUL::size_B>(pK2);
    aie::vector<bf16, MMUL::size_B> B1 = aie::transpose(B01, 8, 8);
    pK2 += MMUL::size_B * 2;

    aie::vector<bf16, MMUL::size_C> acc_C00 = aie::zeros<bf16, MMUL::size_C>();
    aie::vector<bf16, MMUL::size_C> acc_C01 = aie::zeros<bf16, MMUL::size_C>();

    MMUL C00(acc_C00);
    MMUL C01(acc_C01);

    C00.mac(A0, B0);
    C01.mac(A0, B1);

    AIE_PREPARE_FOR_PIPELINING AIE_LOOP_RANGE(7)
    for (unsigned i = 1; i < colQ; ++i) {
        A0 = aie::load_v<MMUL::size_A>(pQ1);
        pQ1 += MMUL::size_A;

        B00 = aie::load_v<MMUL::size_B>(pK1);
        B0 = aie::transpose(B00, 8, 8);
        pK1 += MMUL::size_B * 2;
        B01 = aie::load_v<MMUL::size_B>(pK2);
        B1 = aie::transpose(B01, 8, 8);
        pK2 += MMUL::size_B * 2;

        C00.mac(A0, B0);
        C01.mac(A0, B1);
    }
#if CL_ATTN_PROF
    aie::vector<bf16, 64> r00 = C00.template to_vector<bf16>();
    aie::vector<bf16, 64> r01 = C01.template to_vector<bf16>();
    const uint32_t t1 = prof_now();
    qk_lanes(r00, r01, pY, m, c, lane0, chunk, p0, idx);
    const uint32_t t2 = prof_now();
    prof_mm += t1 - t0;
    prof_up += t2 - t1;
#else
    qk_lanes(C00.template to_vector<bf16>(), C01.template to_vector<bf16>(), pY, m, c, lane0, chunk, p0, idx);
#endif
}

#if CL_ATTN_QKB >= 2
/// The decode's update for 4 lanes at once (lanes lane0..lane0+3, scores in4 = 4 x 16): the element-wise steps on
/// the 64 values together, the max as a pairwise tree, the 4 corrections in one exp call; the scalar steps (max with
/// m, the correction's sub) per lane as in update. Lanes whose row has no keys here get an empty mask: m stays,
/// p = 0 (their results are not used).
inline void update4(aie::vector<bf16, 64> in4, bf16 *__restrict pY, bf16 *__restrict m, float *__restrict c,
                    int lane0, int chunk, int p0, aie::vector<int, 16> idx) {
    uint64_t bits = 0;
    for (int l = 0; l < 4; l++) {
        const int lane = lane0 + l;
        const int left = lane < ATT_LANES ? att_row_len(p0, att_lane_row(lane)) - 16 * chunk : 0;
        if (left <= 0) continue;
        aie::mask<16> mask = aie::le(idx, left < 16 ? left : 16);
        bits |= (uint64_t)mask.to_uint32() << (16 * l);
    }
    aie::mask<64> mask4 = aie::mask<64>::from_uint64(bits);

    aie::vector<bf16, 64> masked = aie::select((bf16)(-0x1.FEp127f), in4, mask4);
    aie::vector<bf16, 32> r32 = aie::max(aie::filter_even(masked, 8), aie::filter_odd(masked, 8));
    aie::vector<bf16, 16> r16 = aie::max(aie::filter_even(r32, 4), aie::filter_odd(r32, 4));
    aie::vector<bf16, 16> r8 = aie::max(aie::filter_even(r16, 2), aie::filter_odd(r16, 2)).template grow<16>();
    bf16 vmax[4];
    bf16 correct[4];
    for (int l = 0; l < 4; l++) {
        bf16 vm = aie::max((bf16)r8[2 * l], (bf16)r8[2 * l + 1]);
        vmax[l] = aie::max(vm, (bf16)m[l]);
        correct[l] = aie::sub((bf16)m[l], vmax[l]);
    }
    aie::vector<bf16, 64> new_m = aie::concat(aie::broadcast<bf16, 16>(vmax[0]), aie::broadcast<bf16, 16>(vmax[1]),
                                              aie::broadcast<bf16, 16>(vmax[2]), aie::broadcast<bf16, 16>(vmax[3]));
    aie::vector<bf16, 64> vec = aie::sub(in4, new_m);
    vec = aie::clamp(vec, aie::broadcast<bf16, 64>(-87.0f), aie::broadcast<bf16, 64>(88.0f));
    aie::accum<accfloat, 16> e0 = getExpBf16(vec.template extract<16>(0));
    aie::accum<accfloat, 16> e1 = getExpBf16(vec.template extract<16>(1));
    aie::accum<accfloat, 16> e2 = getExpBf16(vec.template extract<16>(2));
    aie::accum<accfloat, 16> e3 = getExpBf16(vec.template extract<16>(3));
    aie::vector<bf16, 64> p = aie::concat(e0.template to_vector<bf16>(0), e1.template to_vector<bf16>(0),
                                          e2.template to_vector<bf16>(0), e3.template to_vector<bf16>(0));
    aie::store_v(pY, aie::select((bf16)0, p, mask4));

    aie::vector<bf16, 16> corr_in = aie::zeros<bf16, 16>();
    for (int l = 0; l < 4; l++) corr_in[l] = correct[l];
    corr_in = aie::clamp(corr_in, aie::broadcast<bf16, 16>(-87.0f), aie::broadcast<bf16, 16>(88.0f));
    aie::accum<accfloat, 16> corr_acc = getExpBf16(corr_in);
    aie::vector<float, 16> corr = corr_acc.template to_vector<float>();
    for (int l = 0; l < 4; l++) {
        m[l] = (float)vmax[l];
        c[l] = corr[l];
    }
}
#endif

/// The rest of the decode's _attn_qk for one group (scale, split per head, update), for the lanes whose row still has
/// keys in this chunk, each with its own row's key mask. c00 / c01 = the mmul results for keys 0-7 / 8-15.
void qk_lanes(aie::vector<bf16, 64> c00, aie::vector<bf16, 64> c01, bf16 *__restrict pY, bf16 *__restrict m,
              float *__restrict c, int lane0, int chunk, int p0, aie::vector<int, 16> idx) {
    bool is_first = chunk == 0;
    auto mout0 = aie::interleave_zip(c00, c01, 8);

    aie::vector<bf16, 64> mout2 = aie::mul(mout0.first, (bf16)ATTN_SCALE).template to_vector<bf16>(0);
    aie::vector<bf16, 64> mout3 = aie::mul(mout0.second, (bf16)ATTN_SCALE).template to_vector<bf16>(0);

#if CL_ATTN_QKB >= 2
    update4(mout2, pY, m, c, lane0, chunk, p0, idx);
    update4(mout3, pY + 64, m + 4, c + 4, lane0 + 4, chunk, p0, idx);
    return;
#endif
    alignas(aie::vector_decl_align) aie::vector<bf16, 16> out[8];
    out[0] = mout2.extract<16>(0);
    out[1] = mout2.extract<16>(1);
    out[2] = mout2.extract<16>(2);
    out[3] = mout2.extract<16>(3);
    out[4] = mout3.extract<16>(0);
    out[5] = mout3.extract<16>(1);
    out[6] = mout3.extract<16>(2);
    out[7] = mout3.extract<16>(3);

    for (int l = 0; l < 8; l++) {
        const int lane = lane0 + l;
        if (lane >= ATT_LANES) break;
        const int left = att_row_len(p0, att_lane_row(lane)) - 16 * chunk;
        if (left <= 0) continue;
        aie::mask<16> mask = aie::le(idx, left < 16 ? left : 16);
        aie::vector<bf16, 16> vec = update(m + l, c + l, out[l], mask, is_first);
        aie::store_v(pY + 16 * l, vec);
    }
}

/// q rows [row][head][DH] -> mmul A tiles [group][DH/8][8 lanes][8], lane = row * heads + head, padding lanes 0.
void pack_q(bf16 *__restrict qp, const bf16 *__restrict q_in) {
    const aie::vector<bf16, 8> zero8 = aie::zeros<bf16, 8>();
    for (int g = 0; g < ATT_GROUPS; g++) {
        for (int b = 0; b < ATT_DB; b++) {
            bf16 *dst = qp + (g * ATT_DB + b) * 64;
            for (int l = 0; l < 8; l++) {
                const int lane = g * 8 + l;
                if (lane < ATT_LANES) aie::store_v(dst + l * 8, aie::load_v<8>(q_in + lane * DH + b * 8));
                else aie::store_v(dst + l * 8, zero8);
            }
        }
    }
}

#if CL_ATTN_FAST
/// q rows [row][head][DH] -> bfp16 A tiles [group][DH/8] (8 lanes x 8 dims each), padding lanes 0. Once per pass.
void convert_q(bfp_tiles qa, const bf16 *__restrict q_in) {
    alignas(aie::vector_decl_align) bf16 tile[64];
    const aie::vector<bf16, 8> zero8 = aie::zeros<bf16, 8>();
    for (int g = 0; g < ATT_GROUPS; g++) {
        for (int b = 0; b < ATT_DB; b++) {
            for (int l = 0; l < 8; l++) {
                const int lane = g * 8 + l;
                if (lane < ATT_LANES) aie::store_v(tile + l * 8, aie::load_v<8>(q_in + lane * DH + b * 8));
                else aie::store_v(tile + l * 8, zero8);
            }
            qa.put(g * ATT_DB + b, bfp_a(aie::load_v<64>(tile)));
        }
    }
}

/// K chunk [DH/8][16 keys][8] -> bfp16 B tiles [DH/8][key half]. The decode transposes each tile before the mmul and
/// the emulation transposes it back, so the stored tile is already the emulation's `bt`.
void convert_k(bfp_tiles kb, const bf16 *__restrict k) {
    AIE_PREPARE_FOR_PIPELINING
    for (int i = 0; i < 2 * ATT_DB; i++) {
        kb.put(i, bfp_bt(aie::load_v<64>(k + i * 64)));
    }
}

#if CL_ATTN_FAST >= 2
/// qk_lanes for all 8 lanes of a group with no per-lane branch: a lane whose row has no keys left gets an empty mask,
/// which leaves its m as it is and writes p = 0 (its c is not used again: the kv core has finished that row). The 8
/// correction exps run as one 16-wide getExpBf16 (elementwise LUT), on the decode's own per-lane scalar sub.
void qk_lanes_batch(aie::vector<bf16, 64> c00, aie::vector<bf16, 64> c01, bf16 *__restrict pY, bf16 *__restrict m,
                    float *__restrict c, int lane0, int chunk, int p0, aie::vector<int, 16> idx) {
    auto mout0 = aie::interleave_zip(c00, c01, 8);
    aie::vector<bf16, 64> mout2 = aie::mul(mout0.first, (bf16)ATTN_SCALE).template to_vector<bf16>(0);
    aie::vector<bf16, 64> mout3 = aie::mul(mout0.second, (bf16)ATTN_SCALE).template to_vector<bf16>(0);

    constexpr int min_clamp = -87.0f;
    constexpr int max_clamp = 88.0f;
    aie::vector<bf16, 16> min_value = aie::broadcast<bf16, 16>(min_clamp);
    aie::vector<bf16, 16> max_value = aie::broadcast<bf16, 16>(max_clamp);
    alignas(aie::vector_decl_align) bf16 corr_in[16];
    aie::store_v(corr_in, aie::zeros<bf16, 16>());

    AIE_LOOP_UNROLL_FULL
    for (int l = 0; l < 8; l++) {
        aie::vector<bf16, 16> out = l < 4 ? mout2.extract<16>(l & 3) : mout3.extract<16>(l & 3);
        int left = att_row_len(p0, att_lane_row(lane0 + l)) - 16 * chunk;
        left = left < 0 ? 0 : (left > 16 ? 16 : left);
        aie::mask<16> mask = aie::le(idx, left);

        aie::vector<bf16, 16> masked_vm = aie::select((bf16)(-0x1.FEp127f), out, mask);
        bf16 vm = aie::reduce_max(masked_vm);
        bf16 vmax = aie::max(vm, (bf16)m[l]);
        aie::vector<bf16, 16> Vec = aie::clamp(aie::sub(out, vmax), min_value, max_value);
        aie::accum<accfloat, 16> Outvec = getExpBf16(Vec);
        Vec = Outvec.template to_vector<bf16>(0);
        Vec = aie::select((bf16)0, Vec, mask);
        aie::store_v(pY + 16 * l, Vec);

        corr_in[l] = aie::sub((bf16)m[l], vmax);
        m[l] = (float)vmax;
    }
    aie::vector<bf16, 16> correct_vec = aie::clamp(aie::load_v<16>(corr_in), min_value, max_value);
    aie::accum<accfloat, 16> correct_acc = getExpBf16(correct_vec);
    aie::vector<float, 16> correct_float = correct_acc.template to_vector<float>();
    aie::store_v(c, correct_float.template extract<8>(0));
}
#endif

void qk_group_fast(bfp_tiles qa, bfp_tiles kb, int g, bf16 *__restrict pY, bf16 *__restrict m, float *__restrict c,
                   int chunk, int p0, aie::vector<int, 16> idx) {
    aie::accum<accfloat, 64> acc0(aie::zeros<bf16, 64>());
    aie::accum<accfloat, 64> acc1(aie::zeros<bf16, 64>());
    AIE_PREPARE_FOR_PIPELINING
    for (int b = 0; b < ATT_DB; b++) {
        v64bfp16ebs8 a = qa.get(g * ATT_DB + b);
        acc0 = bfp_mac(a, kb.get(2 * b), acc0);
        acc1 = bfp_mac(a, kb.get(2 * b + 1), acc1);
    }
#if CL_ATTN_FAST >= 2
    qk_lanes_batch(acc0.template to_vector<bf16>(), acc1.template to_vector<bf16>(), pY, m, c, g * 8, chunk, p0, idx);
#else
    qk_lanes(acc0.template to_vector<bf16>(), acc1.template to_vector<bf16>(), pY, m, c, g * 8, chunk, p0, idx);
#endif
}
#endif

extern "C" {

/// One check pass for one KV head: rows t = 0..8 (length p0 + 1 + t) through chunks of 16 keys.
/// S buffer per chunk: p [group][8 lanes][16 keys] bf16, c [group][8] float, info[0] = p0.
/// qp: work buffer for the packed q tiles (CL_ATTN_FAST: for the bfp16 q and K tiles).
void cl_attn_qk(bf16 *__restrict q_in, bf16 *__restrict k_ping, bf16 *__restrict k_pong,
                bf16 *__restrict s_ping, bf16 *__restrict s_pong, int *L, bf16 *__restrict qp) {
    alignas(aie::vector_decl_align) static bf16 m[ATT_LANES_PADDED];
    alignas(aie::vector_decl_align) static float c_local[ATT_LANES_PADDED];
    aie::vector<bf16, 16> neg_inf = aie::broadcast<bf16, 16>(-0x1.FEp127f);
    aie::vector<int, 16> idx;
    for (int _i = 0; _i < 16; _i++) idx[_i] = _i + 1;

    _lock_acquire(q_cons_lock);
    const int p0 = L[0];
#if CL_ATTN_FAST
    constexpr int n_tiles = ATT_GROUPS * ATT_DB + 2 * ATT_DB;
    static_assert(n_tiles * 72 <= ATT_GROUPS * 8 * DH * 2, "bfp16 q and K tiles must fit the qp work buffer");
    v64int8 *wm = (v64int8 *)qp;
    v8int8 *we = (v8int8 *)(wm + n_tiles);
    bfp_tiles qa{wm, we};
    bfp_tiles kb{wm + ATT_GROUPS * ATT_DB, we + ATT_GROUPS * ATT_DB};
    convert_q(qa, q_in);
#else
    pack_q(qp, q_in);
#endif
    for (int i = 0; i < ATT_LANES_PADDED; i += 16) {
        aie::store_v(m + i, neg_inf);
        aie::store_v(c_local + i, aie::zeros<float, 16>());
    }
    const int chunks = att_chunks(att_row_len(p0, ATT_ROWS - 1));
    AIE_LOCK_LOOP_CTR j = 0;
#if CL_ATTN_PROF
    prof_mm = 0;
    prof_up = 0;
#endif
    PROF_DECL
    do {
        _lock_acquire(k_cons_lock);
        _lock_acquire(s_prod_lock);
        PROF_WAIT_DONE
        is_ks_ping = !is_ks_ping;
        bf16 *k = is_ks_ping ? k_ping : k_pong;
        bf16 *s = is_ks_ping ? s_ping : s_pong;
        const int chunk = j;
#if CL_ATTN_FAST
        convert_k(kb, k);
        for (int g = 0; g < ATT_GROUPS; g++) {
            qk_group_fast(qa, kb, g, s + g * 128, m + g * 8, c_local + g * 8, chunk, p0, idx);
        }
#else
        for (int g = 0; g < ATT_GROUPS; g++) {
            qk_group(qp + g * ATT_DB * 64, k, s + g * 128, m + g * 8, c_local + g * 8, g * 8, chunk, p0, idx);
        }
#endif
        float *c = (float *)(s + ATT_S_C);
        for (int g = 0; g < ATT_GROUPS; g++) {
            aie::store_v(c + g * 8, aie::load_v<8>(c_local + g * 8));
        }
        ((int *)(s + ATT_S_INFO))[0] = p0;
        PROF_COMP_DONE
#if CL_ATTN_PROF
        ((uint32_t *)(s + ATT_S_INFO))[1] = prof_wait;
        ((uint32_t *)(s + ATT_S_INFO))[2] = prof_comp;
#if !defined(ATTN_QK_NATIVE_BF16)
        ((uint32_t *)(s + ATT_S_INFO))[3] = prof_mm;
        ((uint32_t *)(s + ATT_S_INFO))[4] = prof_up;
#endif
#endif
        _lock_release(k_prod_lock);
        _lock_release(s_cons_lock);
        j = chunk + 1;
    } while (j < chunks);
    _lock_release(q_prod_lock);
}

}

#else

// 0.5B: Q.K on the native bf16 mmul (S^T = K Q^T, the 4 heads of one row as N, fp32 scores). The decode runs this
// per token; here per row, with the K tiles shared. exp_scaled and update_f32: the decode's attn_qk.cc bodies.
static_assert(Q_HEADS_PER_CU == 4, "S^T = K Q^T takes exactly the 4 heads of one row as the mmul's N");

inline aie::vector<bf16, 16> exp_scaled(aie::vector<float, 16> d) {
    aie::vector<bf16, 16> d_bf16 = aie::accum<accfloat, 16>(d).template to_vector<bf16>();
    aie::vector<bf16, 16> scaled = aie::mul(d_bf16, (bf16)ATTN_SCALE).template to_vector<bf16>(0);
    scaled = aie::clamp(scaled, aie::broadcast<bf16, 16>(-87.0f), aie::broadcast<bf16, 16>(88.0f));
    aie::accum<accfloat, 16> e = getExpBf16(scaled);
    return e.template to_vector<bf16>(0);
}

__attribute__((noinline)) aie::vector<bf16, 16> update_f32(float* m, float* c, aie::vector<float, 16> scores, aie::mask<16>& mask) {
    aie::vector<float, 16> old_m = aie::broadcast<float, 16>(*m);
    aie::vector<float, 16> masked = aie::select(aie::broadcast<float, 16>(-0x1.FEp127f), scores, mask);
    float vmax = aie::reduce_max(aie::max(masked, old_m));
    aie::vector<float, 16> new_m = aie::broadcast<float, 16>(vmax);
    aie::vector<bf16, 16> p = aie::select((bf16)0, exp_scaled(aie::sub(scores, new_m)), mask);
    aie::vector<bf16, 16> correct = exp_scaled(aie::sub(old_m, new_m));
    *m = vmax;
    *c = (float)correct.get(0);
    return p;
}

/// update_f32 without the correction: new max into *m and p. The correction exp_scaled(old m - new m) is done for
/// 16 lanes at once after all rows (element-wise, so each lane gets the same bits).
__attribute__((noinline)) aie::vector<bf16, 16> update_p(float* m, aie::vector<float, 16> scores, aie::mask<16>& mask) {
    aie::vector<float, 16> old_m = aie::broadcast<float, 16>(*m);
    aie::vector<float, 16> masked = aie::select(aie::broadcast<float, 16>(-0x1.FEp127f), scores, mask);
    float vmax = aie::reduce_max(aie::max(masked, old_m));
    aie::vector<float, 16> new_m = aie::broadcast<float, 16>(vmax);
    aie::vector<bf16, 16> p = aie::select((bf16)0, exp_scaled(aie::sub(scores, new_m)), mask);
    *m = vmax;
    return p;
}

/// update_p for the 4 heads of one row at once (CL_ATTN_QKB >= 2): per head the same max; the element-wise steps run
/// on the 64 values together (same ops per value). Returns p of heads 0..3, back to back.
inline aie::vector<bf16, 64> update_p4(float* m, aie::vector<float, 16> h0, aie::vector<float, 16> h1,
                                       aie::vector<float, 16> h2, aie::vector<float, 16> h3, aie::mask<16>& mask) {
    aie::vector<float, 64> scores = aie::concat(h0, h1, h2, h3);
    const uint64_t b = mask.to_uint32();
    aie::mask<64> mask4 = aie::mask<64>::from_uint64(b | (b << 16) | (b << 32) | (b << 48));
#if CL_ATTN_QKB >= 3
    aie::vector<float, 64> masked = aie::select(aie::broadcast<float, 64>(-0x1.FEp127f), scores, mask4);
    aie::vector<float, 32> r32 = aie::max(aie::filter_even(masked, 8), aie::filter_odd(masked, 8));
    aie::vector<float, 16> r16 = aie::max(aie::filter_even(r32, 4), aie::filter_odd(r32, 4));
    aie::vector<float, 8> r8 = aie::max(aie::filter_even(r16, 2), aie::filter_odd(r16, 2));
    aie::vector<float, 4> r4 = aie::max(aie::filter_even(r8, 1), aie::filter_odd(r8, 1));
    aie::vector<float, 4> mx = aie::max(r4, aie::load_v<4>(m));
    float v0 = mx[0];
    float v1 = mx[1];
    float v2 = mx[2];
    float v3 = mx[3];
#else
    const aie::vector<float, 16> low = aie::broadcast<float, 16>(-0x1.FEp127f);
    float v0 = aie::reduce_max(aie::max(aie::select(low, h0, mask), aie::broadcast<float, 16>(m[0])));
    float v1 = aie::reduce_max(aie::max(aie::select(low, h1, mask), aie::broadcast<float, 16>(m[1])));
    float v2 = aie::reduce_max(aie::max(aie::select(low, h2, mask), aie::broadcast<float, 16>(m[2])));
    float v3 = aie::reduce_max(aie::max(aie::select(low, h3, mask), aie::broadcast<float, 16>(m[3])));
#endif
    aie::vector<float, 64> new_m = aie::concat(aie::broadcast<float, 16>(v0), aie::broadcast<float, 16>(v1),
                                               aie::broadcast<float, 16>(v2), aie::broadcast<float, 16>(v3));
    aie::vector<bf16, 64> d_bf16 = aie::accum<accfloat, 64>(aie::sub(scores, new_m)).template to_vector<bf16>();
    aie::vector<bf16, 64> scaled = aie::mul(d_bf16, (bf16)ATTN_SCALE).template to_vector<bf16>(0);
    scaled = aie::clamp(scaled, aie::broadcast<bf16, 64>(-87.0f), aie::broadcast<bf16, 64>(88.0f));
    aie::accum<accfloat, 16> a0 = getExpBf16(scaled.template extract<16>(0));
    aie::vector<bf16, 16> e0 = a0.template to_vector<bf16>(0);
    aie::accum<accfloat, 16> a1 = getExpBf16(scaled.template extract<16>(1));
    aie::vector<bf16, 16> e1 = a1.template to_vector<bf16>(0);
    aie::accum<accfloat, 16> a2 = getExpBf16(scaled.template extract<16>(2));
    aie::vector<bf16, 16> e2 = a2.template to_vector<bf16>(0);
    aie::accum<accfloat, 16> a3 = getExpBf16(scaled.template extract<16>(3));
    aie::vector<bf16, 16> e3 = a3.template to_vector<bf16>(0);
    m[0] = v0;
    m[1] = v1;
    m[2] = v2;
    m[3] = v3;
    return aie::select((bf16)0, aie::concat(e0, e1, e2, e3), mask4);
}

inline aie::vector<bf16, 16> lane_update(float* m, float* c, aie::vector<float, 16> scores, aie::mask<16>& mask) {
#if CL_ATTN_QKB >= 1
    return update_p(m, scores, mask);
#else
    return update_f32(m, c, scores, mask);
#endif
}

/// One row: the decode's native _attn_qk body with this row's q tiles [DH/8][4 heads][8] (32 per tile), then
/// update_f32 for its 4 heads into the lanes 4t..4t+3 of the S buffer.
void qk_row_native(bf16 *__restrict pQ, bf16 *__restrict pK, bf16 *__restrict s, float *__restrict m,
                   float *__restrict c, int t, aie::mask<16> &mask) {
    using MMUL = aie::mmul<8, 8, 4, bf16, bf16, accfloat>;
    constexpr int TILE = 64;
    constexpr unsigned colQ = DH / 8;

    bf16 *__restrict pQ1 = pQ;
    bf16 *__restrict pK1 = pK;
    bf16 *__restrict pK2 = pK + TILE;
    MMUL S0(aie::zeros<accfloat, MMUL::size_C>());
    MMUL S1(aie::zeros<accfloat, MMUL::size_C>());

    AIE_PREPARE_FOR_PIPELINING AIE_LOOP_RANGE(8)
    for (unsigned i = 0; i < colQ; ++i) {
        aie::vector<bf16, MMUL::size_B> qT = aie::transpose(aie::load_v<MMUL::size_B>(pQ1), 4, 8);
        pQ1 += MMUL::size_B;
        S0.mac(aie::load_v<MMUL::size_A>(pK1), qT);
        pK1 += TILE * 2;
        S1.mac(aie::load_v<MMUL::size_A>(pK2), qT);
        pK2 += TILE * 2;
    }

    auto heads_02_13 = aie::interleave_unzip(S0.template to_vector<float>(), S1.template to_vector<float>(), 1);
    auto heads_0_2 = aie::interleave_unzip(heads_02_13.first.template extract<16>(0), heads_02_13.first.template extract<16>(1), 1);
    auto heads_1_3 = aie::interleave_unzip(heads_02_13.second.template extract<16>(0), heads_02_13.second.template extract<16>(1), 1);

    const int lane = 4 * t;
#if CL_ATTN_QKB >= 4
    aie::vector<float, 64> scores = aie::concat(heads_0_2.first, heads_1_3.first, heads_0_2.second, heads_1_3.second);
    const uint64_t b = mask.to_uint32();
    aie::mask<64> mask4 = aie::mask<64>::from_uint64(b | (b << 16) | (b << 32) | (b << 48));
    aie::vector<float, 64> masked = aie::select(aie::broadcast<float, 64>(-0x1.FEp127f), scores, mask4);
    aie::vector<float, 32> r32 = aie::max(aie::filter_even(masked, 8), aie::filter_odd(masked, 8));
    aie::vector<float, 16> r16 = aie::max(aie::filter_even(r32, 4), aie::filter_odd(r32, 4));
    aie::vector<float, 8> r8 = aie::max(aie::filter_even(r16, 2), aie::filter_odd(r16, 2));
    aie::vector<float, 4> r4 = aie::max(aie::filter_even(r8, 1), aie::filter_odd(r8, 1));
    aie::store_v(m + lane, aie::max(r4, aie::load_v<4>(m + lane)));
    aie::store_v((float *)(s + ATT_S_SC) + lane * 16, scores);
    return;
#endif
    bf16 *pY = s + (lane / 8) * 128 + (lane % 8) * 16;
#if CL_ATTN_QKB >= 2
    aie::store_v(pY, update_p4(m + lane, heads_0_2.first, heads_1_3.first, heads_0_2.second, heads_1_3.second, mask));
#else
    aie::store_v(pY, lane_update(m + lane + 0, c + lane + 0, heads_0_2.first, mask));
    aie::store_v(pY + 16, lane_update(m + lane + 1, c + lane + 1, heads_1_3.first, mask));
    aie::store_v(pY + 32, lane_update(m + lane + 2, c + lane + 2, heads_0_2.second, mask));
    aie::store_v(pY + 48, lane_update(m + lane + 3, c + lane + 3, heads_1_3.second, mask));
#endif
}

extern "C" {

/// One check pass for one KV head (0.5B). Same S buffer layout as the 1.5B path: lane = row * 4 + head.
void cl_attn_qk(bf16 *__restrict q_in, bf16 *__restrict k_ping, bf16 *__restrict k_pong,
                bf16 *__restrict s_ping, bf16 *__restrict s_pong, int *L, bf16 *__restrict qp) {
    alignas(aie::vector_decl_align) static float m[ATT_LANES_PADDED];
    alignas(aie::vector_decl_align) static float c_local[ATT_LANES_PADDED];
    alignas(aie::vector_decl_align) static float m_old[ATT_LANES_PADDED];
    aie::vector<int, 16> idx;
    for (int _i = 0; _i < 16; _i++) idx[_i] = _i + 1;

    _lock_acquire(q_cons_lock);
    const int p0 = L[0];
    for (int t = 0; t < ATT_ROWS; t++) {
        for (int b = 0; b < ATT_DB; b++) {
            for (int h = 0; h < 4; h++) {
                aie::store_v(qp + (t * ATT_DB + b) * 32 + h * 8, aie::load_v<8>(q_in + (t * 4 + h) * DH + b * 8));
            }
        }
    }
    for (int i = 0; i < ATT_LANES_PADDED; i += 16) {
        aie::store_v(m + i, aie::broadcast<float, 16>(-0x1.FEp127f));
        aie::store_v(c_local + i, aie::zeros<float, 16>());
    }
    const int chunks = att_chunks(att_row_len(p0, ATT_ROWS - 1));
    AIE_LOCK_LOOP_CTR j = 0;
    PROF_DECL
    do {
        _lock_acquire(k_cons_lock);
        _lock_acquire(s_prod_lock);
        PROF_WAIT_DONE
        is_ks_ping = !is_ks_ping;
        bf16 *k = is_ks_ping ? k_ping : k_pong;
        bf16 *s = is_ks_ping ? s_ping : s_pong;
        const int chunk = j;
#if CL_ATTN_QKB >= 4
        for (int i = 0; i < ATT_LANES_PADDED; i += 16) {
            aie::store_v((float *)(s + ATT_S_MO) + i, aie::load_v<16>(m + i));
        }
#elif CL_ATTN_QKB >= 1
        for (int i = 0; i < ATT_LANES_PADDED; i += 16) aie::store_v(m_old + i, aie::load_v<16>(m + i));
#endif
        for (int t = 0; t < ATT_ROWS; t++) {
            const int left = att_row_len(p0, t) - 16 * chunk;
            if (left <= 0) continue;
            aie::mask<16> mask = aie::le(idx, left < 16 ? left : 16);
            qk_row_native(qp + t * ATT_DB * 32, k, s, m, c_local, t, mask);
        }
#if CL_ATTN_QKB >= 4
        for (int i = 0; i < ATT_LANES_PADDED; i += 16) {
            aie::store_v((float *)(s + ATT_S_MN) + i, aie::load_v<16>(m + i));
        }
#elif CL_ATTN_QKB >= 1
        for (int i = 0; i < ATT_LANES_PADDED; i += 16) {
            aie::vector<bf16, 16> corr = exp_scaled(aie::sub(aie::load_v<16>(m_old + i), aie::load_v<16>(m + i)));
            aie::accum<accfloat, 16> corr_acc;
            corr_acc.from_vector(corr);
            aie::store_v(c_local + i, corr_acc.template to_vector<float>());
        }
#endif
#if CL_ATTN_QKB < 4
        float *c = (float *)(s + ATT_S_C);
        for (int g = 0; g < ATT_GROUPS; g++) {
            aie::store_v(c + g * 8, aie::load_v<8>(c_local + g * 8));
        }
#endif
        ((int *)(s + ATT_S_INFO))[0] = p0;
        PROF_COMP_DONE
#if CL_ATTN_PROF
        ((uint32_t *)(s + ATT_S_INFO))[1] = prof_wait;
        ((uint32_t *)(s + ATT_S_INFO))[2] = prof_comp;
#endif
        _lock_release(k_prod_lock);
        _lock_release(s_cons_lock);
        j = chunk + 1;
    } while (j < chunks);
    _lock_release(q_prod_lock);
}

}

#endif
