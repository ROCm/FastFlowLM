// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#include "model_spec.h"
#include "aie_kernel_utils.h"
#include "aie_array_layout.h"
#include "q8_core.h"

#ifndef CL_ROWS
#define CL_ROWS 9
#endif
#ifndef CL_REPEAT
#define CL_REPEAT 1
#endif

constexpr int L  = CL_ROWS;
constexpr int RB = Q4NX_ROW_BLOCK_SIZE;
constexpr int CB = Q4NX_COL_BLOCK_SIZE;
constexpr int GS = Q4NX_GROUP_SIZE;
constexpr int PROJ_CORES = 16;
constexpr int ROWS_PER_ROUND = PROJ_CORES * RB;

static_assert(L == 9, "the row passes below are 3 + 3 + 3");
static_assert((DQ + DK + DV) % ROWS_PER_ROUND == 0 && MODEL_DIM % ROWS_PER_ROUND == 0);
static_assert((2 * INTERMEDIATE_SIZE) % ROWS_PER_ROUND == 0);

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

constexpr int CHUNK_GROUPS = 4;
constexpr int NUM_CHUNKS = CB / GS / CHUNK_GROUPS;

alignas(aie::vector_decl_align) static bf16 wq_chunk[CHUNK_GROUPS * GS * PARALLEL_ROWS];

inline void convert_chunk(const int8 * qs) {
    constexpr int LOADS = CHUNK_GROUPS * GS * PARALLEL_ROWS / INT8_PER_LOAD;
    const int8 * it_quant = qs;
    bf16 * it_out = wq_chunk;
    AIE_PREPARE_FOR_PIPELINING
    AIE_LOOP_RANGE(LOADS, LOADS)
    AIE_LOOP_UNROLL(4)
    for (int l = 0; l < LOADS; l++) {
        aie::vector<int8, INT8_PER_LOAD> q_raw = aie::load_v<INT8_PER_LOAD>(it_quant);
        it_quant += INT8_PER_LOAD;
        aie::accum<accfloat, INT8_PER_LOAD> q_acc;
        q_acc.from_vector(aie::to_float(q_raw, 0));
        aie::store_v(it_out, q_acc.template to_vector<bf16>());
        it_out += INT8_PER_LOAD;
    }
}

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
    for (int ch = 0; ch < NUM_CHUNKS; ch++) {
        const int g0 = ch * CHUNK_GROUPS;
        convert_chunk(w->qs + g0 * GS * PARALLEL_ROWS);
        rows_pass<0, 3>(y_acc, x, w->scales, g0);
        rows_pass<3, 3>(y_acc, x, w->scales, g0);
        rows_pass<6, 3>(y_acc, x, w->scales, g0);
    }
}

/// One projection: `rounds` row blocks of this core, each over k_blocks weight blocks, 9 rows of x per block.
static void proj9(int rounds, int k_blocks,
                  bf16* y_ping, bf16* y_pong, q80_block_t* w_ping, q80_block_t* w_pong, bf16* x_ping, bf16* x_pong) {
    float * y_acc = y_acc_buf;
    for (int r = 0; r < rounds; r++) {
        AIE_LOOP_UNROLL_FULL
        for (int t = 0; t < L; t++) {
            aie::store_v(y_acc + t * RB, aie::zeros<float, RB>());
        }
        for (AIE_LOCK_LOOP_CTR j = 0; j < k_blocks; j++) {
            _lock_acquire(x_cons_lock);
            is_x_ping = !is_x_ping;
            bf16* x_using = is_x_ping ? x_ping : x_pong;
            _lock_acquire(w_cons_lock);
            is_w_ping = !is_w_ping;
            q80_block_t* w_using = is_w_ping ? w_ping : w_pong;
            for (int rep = 0; rep < CL_REPEAT; rep++) {
                q80_block_rows_convb(y_acc, x_using, w_using);
            }
            _lock_release(w_prod_lock);
            _lock_release(x_prod_lock);
        }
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

constexpr int LM_HEAD_ROUNDS = (VOCAB_SIZE + ROWS_PER_ROUND - 1) / ROWS_PER_ROUND;

extern "C" {

/// One call = one dispatch. mode[0] == 0: the four projections of one decoder layer, in the decode's order
/// (proj_main.cc). mode[0] == 1: the LM head, LM_HEAD_ROUNDS rounds of 512 vocab rows over K = MODEL_DIM.
void cl_proj(
    bf16* y_ping, bf16* y_pong,
    q80_block_t* w_ping, q80_block_t* w_pong,
    bf16* x_ping, bf16* x_pong,
    int32_t* mode
){
    _lock_acquire(x_cons_lock);
    _lock_release(x_cons_lock);
    const volatile int32_t* rtp_mode = mode;
    if (rtp_mode[0] == 1) {
        proj9(LM_HEAD_ROUNDS, MODEL_DIM / CB, y_ping, y_pong, w_ping, w_pong, x_ping, x_pong);
        return;
    }
    proj9((DQ + DK + DV) / ROWS_PER_ROUND, MODEL_DIM / CB, y_ping, y_pong, w_ping, w_pong, x_ping, x_pong);
    proj9(MODEL_DIM / ROWS_PER_ROUND, DQ / CB, y_ping, y_pong, w_ping, w_pong, x_ping, x_pong);
    proj9(2 * INTERMEDIATE_SIZE / ROWS_PER_ROUND, MODEL_DIM / CB, y_ping, y_pong, w_ping, w_pong, x_ping, x_pong);
    proj9(MODEL_DIM / ROWS_PER_ROUND, INTERMEDIATE_SIZE / CB, y_ping, y_pong, w_ping, w_pong, x_ping, x_pong);
}

}
