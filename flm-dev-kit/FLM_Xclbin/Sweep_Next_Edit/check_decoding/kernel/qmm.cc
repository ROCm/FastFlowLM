// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#include "model_spec.h"
#include "aie_kernel_utils.h"
#include "aie_array_layout.h"
#include "q8_core.h"

#define VAR_REF1    0
#define VAR_LOOP9   1
#define VAR_SHARED9 2
#define VAR_CONV9   3
#define VAR_CONVB   4

#ifndef VARIANT
#define VARIANT VAR_REF1
#endif
#ifndef L_TOKENS
#define L_TOKENS 1
#endif
#ifndef K_DIM
#define K_DIM 1536
#endif
#ifndef ROWS_PER_PASS
#define ROWS_PER_PASS 3
#endif
#ifndef COMPUTE_REPEAT
#define COMPUTE_REPEAT 1
#endif

constexpr int L        = L_TOKENS;
constexpr int K_BLOCKS = K_DIM / Q4NX_COL_BLOCK_SIZE;
constexpr int RB       = Q4NX_ROW_BLOCK_SIZE;
constexpr int CB       = Q4NX_COL_BLOCK_SIZE;
constexpr int GS       = Q4NX_GROUP_SIZE;

static_assert(K_DIM % CB == 0);
#if VARIANT == VAR_REF1
static_assert(L == 1);
#endif

constexpr int x_prod_lock = 0;
constexpr int x_cons_lock = 1;
constexpr int w_prod_lock = 2;
constexpr int w_cons_lock = 3;
constexpr int y_prod_lock = 4;
constexpr int y_cons_lock = 5;

AIE_PERSIST_ZERO bool is_y_ping = false;
AIE_PERSIST_ZERO bool is_w_ping = false;
AIE_PERSIST_ZERO bool is_x_ping = false;

alignas(aie::vector_decl_align) static float y_acc_buf[L * RB];

#if VARIANT == VAR_SHARED9
static_assert(L % ROWS_PER_PASS == 0);

/// y_acc[t] += W x[t] for one Q8_0 32x256 block and L token rows, with each row's
/// operations exactly those of _q80_block (q8_core.h) at QMM_LIMB_PRECISION 0.
inline void q80_block_rows(float * y_acc, const bf16 * x, const q80_block_t * w) {
    constexpr int R = ROWS_PER_PASS;
    constexpr int NUM_GROUPS = CB / GS;

    for (int g = 0; g < NUM_GROUPS; g++) {
        const int8 * q_group = w->qs + g * GS * PARALLEL_ROWS;
        aie::vector<bf16, PARALLEL_ROWS> a_scales = aie::load_v<PARALLEL_ROWS>(w->scales + g * PARALLEL_ROWS);

        for (int h = 0; h < L / R; h++) {
            aie::vector<bf16, GS> b_col[R];
            aie::accum<accfloat, PARALLEL_ROWS> t[R];
            AIE_LOOP_UNROLL_FULL
            for (int r = 0; r < R; r++) {
                b_col[r] = aie::load_v<GS>(x + (h * R + r) * CB + g * GS);
                t[r].from_vector(aie::zeros<bf16, PARALLEL_ROWS>());
            }

            const int8 * it_quant = q_group;
            AIE_PREPARE_FOR_PIPELINING
            AIE_LOOP_RANGE(Q8_LOADS_PER_GROUP, Q8_LOADS_PER_GROUP)
            for (int l = 0; l < Q8_LOADS_PER_GROUP; l++) {
                aie::vector<int8, INT8_PER_LOAD> q_raw = aie::load_v<INT8_PER_LOAD>(it_quant);
                it_quant += INT8_PER_LOAD;
                aie::accum<accfloat, INT8_PER_LOAD> q_acc;
                q_acc.from_vector(aie::to_float(q_raw, 0));
                aie::vector<bf16, INT8_PER_LOAD> q_bf16 = q_acc.template to_vector<bf16>();

                AIE_LOOP_UNROLL_FULL
                for (int k = 0; k < Q8_COLS_PER_LOAD; k++) {
                    AIE_LOOP_UNROLL_FULL
                    for (int r = 0; r < R; r++) {
                        t[r] = aie::mac(t[r], q_bf16.template extract<PARALLEL_ROWS>(k),
                                        b_col[r].get(l * Q8_COLS_PER_LOAD + k));
                    }
                }
            }

            AIE_LOOP_UNROLL_FULL
            for (int r = 0; r < R; r++) {
                float * c = y_acc + (h * R + r) * PARALLEL_ROWS;
                aie::accum<accfloat, PARALLEL_ROWS> c_accum;
                c_accum.from_vector(aie::load_v<PARALLEL_ROWS>(c));
                c_accum = aie::mac(c_accum, t[r].template to_vector<bf16>(), a_scales);
                aie::store_v(c, c_accum.template to_vector<float>());
            }
        }
    }
}
#endif

#if VARIANT == VAR_CONV9
static_assert(L % ROWS_PER_PASS == 0);
#ifndef INNER_UNROLL
#define INNER_UNROLL 1
#endif

alignas(aie::vector_decl_align) static bf16 wq_group[GS * PARALLEL_ROWS];

/// Same per-row operations as q80_block_rows, but each 32-column group is converted to bf16 once, into wq_group,
/// and the row passes read it from there.
inline void q80_block_rows_conv(float * y_acc, const bf16 * x, const q80_block_t * w) {
    constexpr int R = ROWS_PER_PASS;
    constexpr int NUM_GROUPS = CB / GS;

    for (int g = 0; g < NUM_GROUPS; g++) {
        const int8 * it_quant = w->qs + g * GS * PARALLEL_ROWS;
        AIE_PREPARE_FOR_PIPELINING
        AIE_LOOP_RANGE(Q8_LOADS_PER_GROUP, Q8_LOADS_PER_GROUP)
        for (int l = 0; l < Q8_LOADS_PER_GROUP; l++) {
            aie::vector<int8, INT8_PER_LOAD> q_raw = aie::load_v<INT8_PER_LOAD>(it_quant);
            it_quant += INT8_PER_LOAD;
            aie::accum<accfloat, INT8_PER_LOAD> q_acc;
            q_acc.from_vector(aie::to_float(q_raw, 0));
            aie::store_v(wq_group + l * INT8_PER_LOAD, q_acc.template to_vector<bf16>());
        }
        aie::vector<bf16, PARALLEL_ROWS> a_scales = aie::load_v<PARALLEL_ROWS>(w->scales + g * PARALLEL_ROWS);

        for (int h = 0; h < L / R; h++) {
            aie::vector<bf16, GS> b_col[R];
            aie::accum<accfloat, PARALLEL_ROWS> t[R];
            AIE_LOOP_UNROLL_FULL
            for (int r = 0; r < R; r++) {
                b_col[r] = aie::load_v<GS>(x + (h * R + r) * CB + g * GS);
                t[r].from_vector(aie::zeros<bf16, PARALLEL_ROWS>());
            }

            const bf16 * it_w = wq_group;
            AIE_PREPARE_FOR_PIPELINING
            AIE_LOOP_RANGE(GS, GS)
            AIE_LOOP_UNROLL(INNER_UNROLL)
            for (int k = 0; k < GS; k++) {
                aie::vector<bf16, PARALLEL_ROWS> col = aie::load_v<PARALLEL_ROWS>(it_w);
                it_w += PARALLEL_ROWS;
                AIE_LOOP_UNROLL_FULL
                for (int r = 0; r < R; r++) {
                    t[r] = aie::mac(t[r], col, b_col[r].get(k));
                }
            }

            AIE_LOOP_UNROLL_FULL
            for (int r = 0; r < R; r++) {
                float * c = y_acc + (h * R + r) * PARALLEL_ROWS;
                aie::accum<accfloat, PARALLEL_ROWS> c_accum;
                c_accum.from_vector(aie::load_v<PARALLEL_ROWS>(c));
                c_accum = aie::mac(c_accum, t[r].template to_vector<bf16>(), a_scales);
                aie::store_v(c, c_accum.template to_vector<float>());
            }
        }
    }
}
#endif

#if VARIANT == VAR_CONVB
#ifndef PASS_SPLIT
#define PASS_SPLIT 333
#endif
#ifndef CONV_UNROLL
#define CONV_UNROLL 4
#endif

// Groups converted per chunk: the converted chunk must fit the core's free data memory next to the IRON buffers.
constexpr int CHUNK_GROUPS = 4;
constexpr int NUM_CHUNKS = CB / GS / CHUNK_GROUPS;

alignas(aie::vector_decl_align) static bf16 wq_chunk[CHUNK_GROUPS * GS * PARALLEL_ROWS];

/// CHUNK_GROUPS groups of the block to bf16, column major like the int8 quants, in one loop.
inline void convert_chunk(const int8 * qs) {
    constexpr int LOADS = CHUNK_GROUPS * GS * PARALLEL_ROWS / INT8_PER_LOAD;
    const int8 * it_quant = qs;
    bf16 * it_out = wq_chunk;
    AIE_PREPARE_FOR_PIPELINING
    AIE_LOOP_RANGE(LOADS, LOADS)
    AIE_LOOP_UNROLL(CONV_UNROLL)
    for (int l = 0; l < LOADS; l++) {
        aie::vector<int8, INT8_PER_LOAD> q_raw = aie::load_v<INT8_PER_LOAD>(it_quant);
        it_quant += INT8_PER_LOAD;
        aie::accum<accfloat, INT8_PER_LOAD> q_acc;
        q_acc.from_vector(aie::to_float(q_raw, 0));
        aie::store_v(it_out, q_acc.template to_vector<bf16>());
        it_out += INT8_PER_LOAD;
    }
}

/// Rows [ROW0, ROW0 + R) of y_acc += W x over the converted chunk; per row the operations of _q80_block.
template <int ROW0, int R>
inline void rows_pass(float * y_acc, const bf16 * x, const bf16 * scales, int g0) {
    const bf16 * it_w = wq_chunk;
    for (int gc = 0; gc < CHUNK_GROUPS; gc++) {
        const int g = g0 + gc;
        aie::vector<bf16, GS> b_col[R];
        aie::accum<accfloat, PARALLEL_ROWS> t[R];
        AIE_LOOP_UNROLL_FULL
        for (int r = 0; r < R; r++) {
            b_col[r] = aie::load_v<GS>(x + (ROW0 + r) * CB + g * GS);
            t[r].from_vector(aie::zeros<bf16, PARALLEL_ROWS>());
        }
        AIE_PREPARE_FOR_PIPELINING
        AIE_LOOP_RANGE(GS, GS)
        for (int k = 0; k < GS; k++) {
            aie::vector<bf16, PARALLEL_ROWS> col = aie::load_v<PARALLEL_ROWS>(it_w);
            it_w += PARALLEL_ROWS;
            AIE_LOOP_UNROLL_FULL
            for (int r = 0; r < R; r++) {
                t[r] = aie::mac(t[r], col, b_col[r].get(k));
            }
        }
        aie::vector<bf16, PARALLEL_ROWS> a_scales = aie::load_v<PARALLEL_ROWS>(scales + g * PARALLEL_ROWS);
        AIE_LOOP_UNROLL_FULL
        for (int r = 0; r < R; r++) {
            float * c = y_acc + (ROW0 + r) * PARALLEL_ROWS;
            aie::accum<accfloat, PARALLEL_ROWS> c_accum;
            c_accum.from_vector(aie::load_v<PARALLEL_ROWS>(c));
            c_accum = aie::mac(c_accum, t[r].template to_vector<bf16>(), a_scales);
            aie::store_v(c, c_accum.template to_vector<float>());
        }
    }
}

inline void q80_block_rows_convb(float * y_acc, const bf16 * x, const q80_block_t * w) {
    static_assert(L == 9);
    for (int ch = 0; ch < NUM_CHUNKS; ch++) {
        const int g0 = ch * CHUNK_GROUPS;
        convert_chunk(w->qs + g0 * GS * PARALLEL_ROWS);
#if PASS_SPLIT == 333
        rows_pass<0, 3>(y_acc, x, w->scales, g0);
        rows_pass<3, 3>(y_acc, x, w->scales, g0);
        rows_pass<6, 3>(y_acc, x, w->scales, g0);
#elif PASS_SPLIT == 54
        rows_pass<0, 5>(y_acc, x, w->scales, g0);
        rows_pass<5, 4>(y_acc, x, w->scales, g0);
#elif PASS_SPLIT == 441
        rows_pass<0, 4>(y_acc, x, w->scales, g0);
        rows_pass<4, 4>(y_acc, x, w->scales, g0);
        rows_pass<8, 1>(y_acc, x, w->scales, g0);
#else
#error "PASS_SPLIT: 333, 54 or 441"
#endif
    }
}
#endif

#if VARIANT >= 10
#include "attn_timing.h"

// Attention compute timing (bench only): one streamed "weight block" stands in for one 16-key KV chunk of one KV head
// (K = first 4 KB, V = next 4 KB); x stands in for Q. Results are not used, only the time per chunk.
//   10: QK core work of one decode step (one 8-lane group, 3 heads updated)
//   11: QK core work of a 9-row check (27 heads in 4 groups of 8 lanes: 8 + 8 + 8 + 3 updated)
//   12: PV core work of one decode step (calculate_l + attn_fv, one group)
//   13: PV core work of a 9-row check (4 groups)
alignas(aie::vector_decl_align) static bf16 s_buf[8 * 16 + 16];
alignas(aie::vector_decl_align) static bf16 m_buf[16];
alignas(aie::vector_decl_align) static float c_buf[16];
alignas(aie::vector_decl_align) static float l_buf[16];
#if VARIANT >= 12
alignas(aie::vector_decl_align) static float yv_buf[8 * DH];
#endif

inline void attn_chunk(const bf16 * q, const q80_block_t * w) {
    bf16 * k = (bf16 *)w;
    bf16 * v = k + 16 * DH;
    aie::vector<int, 16> idx;
    for (int i = 0; i < 16; i++) idx[i] = i + 1;
    aie::mask<16> mask = aie::le(idx, 15);
    bool is_first = false;
#if VARIANT == 10
    _attn_qk_n<DH / 8, GQA_R, GQA_S, GQA_T, 3>((bf16 *)q, k, s_buf, m_buf, c_buf, mask, is_first);
#elif VARIANT == 11
    _attn_qk_n<DH / 8, GQA_R, GQA_S, GQA_T, 8>((bf16 *)q, k, s_buf, m_buf, c_buf, mask, is_first);
    _attn_qk_n<DH / 8, GQA_R, GQA_S, GQA_T, 8>((bf16 *)q + 8 * DH, k, s_buf, m_buf, c_buf, mask, is_first);
    _attn_qk_n<DH / 8, GQA_R, GQA_S, GQA_T, 8>((bf16 *)q, k, s_buf, m_buf, c_buf, mask, is_first);
    _attn_qk_n<DH / 8, GQA_R, GQA_S, GQA_T, 3>((bf16 *)q + 8 * DH, k, s_buf, m_buf, c_buf, mask, is_first);
#elif VARIANT == 12
    calculate_l(s_buf, c_buf, l_buf);
    attn_fv<DH / 8, GQA_R, GQA_S, GQA_T>(s_buf, v, yv_buf, c_buf);
#else
    for (int g = 0; g < 4; g++) {
        calculate_l(s_buf, c_buf, l_buf);
        attn_fv<DH / 8, GQA_R, GQA_S, GQA_T>(s_buf, v, yv_buf, c_buf);
    }
#endif
}
#endif

extern "C" {

/// One call = one round: this core's 32-row block of y for all L rows, over K_BLOCKS weight blocks.
void qmm(
    bf16* y_ping, bf16* y_pong,
    q80_block_t* w_ping, q80_block_t* w_pong,
    bf16* x_ping, bf16* x_pong
){
    float * y_acc = y_acc_buf;

#if VARIANT == VAR_REF1
    qmm_accum_t c_accum;
    _QMM_zero(c_accum, y_acc);
#else
    AIE_LOOP_UNROLL_FULL
    for (int t = 0; t < L; t++) {
        aie::store_v(y_acc + t * RB, aie::zeros<float, RB>());
    }
#endif

    for (AIE_LOCK_LOOP_CTR j = 0; j < K_BLOCKS; j++) {
        _lock_acquire(x_cons_lock);
        is_x_ping = !is_x_ping;
        bf16* x_using = is_x_ping ? x_ping : x_pong;
        _lock_acquire(w_cons_lock);
        is_w_ping = !is_w_ping;
        q80_block_t* w_using = is_w_ping ? w_ping : w_pong;

#if VARIANT == VAR_REF1
        for (int rep = 0; rep < COMPUTE_REPEAT; rep++) {
            if (rep + 1 == COMPUTE_REPEAT) {
                _QMM_x_bf16<RB, CB>(c_accum, y_acc, x_using, w_using, nullptr);
            } else {
                qmm_accum_t junk;
                _QMM_zero(junk, y_acc);
                _QMM_x_bf16<RB, CB>(junk, y_acc, x_using, w_using, nullptr);
                aie::store_v(y_acc, junk.c.template to_vector<float>());
            }
        }
#elif VARIANT == VAR_LOOP9
        for (int rep = 0; rep < COMPUTE_REPEAT; rep++) {
            for (int t = 0; t < L; t++) {
                aie::accum<accfloat, PARALLEL_ROWS> acc;
                acc.from_vector(aie::load_v<PARALLEL_ROWS>(y_acc + t * RB));
                _q80_block(acc, x_using + t * CB, w_using);
                if (rep + 1 == COMPUTE_REPEAT) {
                    aie::store_v(y_acc + t * RB, acc.template to_vector<float>());
                }
            }
        }
#elif VARIANT == VAR_SHARED9
        for (int rep = 0; rep < COMPUTE_REPEAT; rep++) {
            q80_block_rows(y_acc, x_using, w_using);
        }
#elif VARIANT == VAR_CONV9
        for (int rep = 0; rep < COMPUTE_REPEAT; rep++) {
            q80_block_rows_conv(y_acc, x_using, w_using);
        }
#elif VARIANT >= 10
        for (int rep = 0; rep < COMPUTE_REPEAT; rep++) {
            attn_chunk(x_using, w_using);
        }
#else
        for (int rep = 0; rep < COMPUTE_REPEAT; rep++) {
            q80_block_rows_convb(y_acc, x_using, w_using);
        }
#endif
        _lock_release(w_prod_lock);
        _lock_release(x_prod_lock);
    }

#if VARIANT == VAR_REF1
    _QMM_finalize(y_acc, c_accum);
#endif

    _lock_acquire(y_prod_lock);
    is_y_ping = !is_y_ping;
    bf16* y_using = is_y_ping ? y_ping : y_pong;
    AIE_LOOP_UNROLL_FULL
    for (int t = 0; t < L; t++) {
        copy_float_to_bf16<RB>(y_using + t * RB, y_acc + t * RB);
    }
    _lock_release(y_cons_lock);
}
}
