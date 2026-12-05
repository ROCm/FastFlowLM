// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.

#include "aie_array_layout.h"
#include "aie_kernel_utils.h"
#include "typedef.hpp"

#include "passThroughCommon.hpp"
#include "nonLinearFunction.h"


void share_expert_output_gate(
    bf16* restrict hidden_state_in, // 1 x MODEL_DIM
    bf16* shared_expert_gate_weight, // 1 x MODEL_DIM
    bf16* shared_expert_output // 1 x MODEL_DIM
){
    // equation is sigmoid( shared_expert_gate_weight dot_prod hidden_state_in ) * shared_expert_output
    static constexpr int vec_size = 32;
    static_assert(MODEL_DIM % vec_size == 0);
    static_assert(MODEL_DIM >= vec_size);

    // manually unroll first iteration
    aie::vector<bf16, vec_size> hidd_vec = aie::load_v<vec_size>(hidden_state_in);
    aie::vector<bf16, vec_size> gate_vec = aie::load_v<vec_size>(shared_expert_gate_weight);
    aie::accum<accfloat, vec_size> mul_acc = aie::mul(hidd_vec, gate_vec);

    AIE_PREPARE_FOR_PIPELINING
    AIE_LOOP_RANGE(MODEL_DIM/vec_size, MODEL_DIM/vec_size)
    for(int i = vec_size; i < MODEL_DIM; i += vec_size){
        hidd_vec = aie::load_v<vec_size>(hidden_state_in + i);
        gate_vec = aie::load_v<vec_size>(shared_expert_gate_weight + i);

        mul_acc = aie::mac(mul_acc, hidd_vec, gate_vec);
    }
    bf16 gate_scale = aie::reduce_add(mul_acc.template to_vector<float>());

    aie::vector<bf16, vec_size> gate_scale_vec = aie::broadcast<bf16, vec_size>((bf16)gate_scale);
    aie::vector<bf16, vec_size> gate_scale_sigmoid_vec = getSigmoidBf16_nonLUT<vec_size, bf16>(gate_scale_vec);

    // apply scalar gate to shared_expert_output
    AIE_PREPARE_FOR_PIPELINING
    AIE_LOOP_RANGE(MODEL_DIM/vec_size, MODEL_DIM/vec_size)
    for(int i = 0; i < MODEL_DIM; i += vec_size){
        aie::vector<bf16, vec_size> shared_expert_vec = aie::load_v<vec_size>(shared_expert_output + i);
        aie::vector<bf16, vec_size> res = aie::mul(shared_expert_vec, gate_scale_sigmoid_vec);
        aie::store_v(shared_expert_output + i, res);
    }
}


extern "C" {

// Qwen4-35B-A3B Option B: Host-Passthrough Hyper-Connections on CT[0][2].
// Host computes 4-stream Hyper-Connection pre-norm/mix and post-sublayer inject on CPU;
// this core passes h_attn_in -> proj_engine (+ ab_proj on linear layers), streams raw
// attn_out/ssm_out back to host on IT[2].S2MM[1], then passes h_mlp_in -> glu/router and
// proj_engine, applies shared_expert_output_gate, and streams raw mlp_out back to host.
//
// x_cons_lock acquisitions per layer = 5 (odd):
//   1. h_attn_in      (IT[2].MM2S[0], pkt_id=0)
//   2. attn/ssm_out   (aux_mt.OUT,    pkt_id=0)
//   3. h_mlp_in       (IT[2].MM2S[0], pkt_id=0)
//   4. shared_exp_out (aux_mt.OUT,    pkt_id=0)
//   5. mlp_out        (glu.D_out,     pkt_id=11)
// Across LAYER_PERIOD=4 layers that is 20 (even) transfers; is_x_ping persists across
// calls in .data (AIE_PERSIST_ZERO) and stays 1:1 with S2MM[0]'s x_ping/x_pong BDs.
void rms_residual(
    bf16 *y,
    bf16 *restrict x_ping,
    bf16 *restrict x_pong,
    bf16 *restrict w,
    bf16 *y_out,
    bf16 *restrict x_buf
){
    (void)x_buf;

    constexpr int w_prod_lock = 0;
    constexpr int w_cons_lock = 1;
    constexpr int y_prod_lock = 2;
    constexpr int y_cons_lock = 3;
    constexpr int x_prod_lock = 4;
    constexpr int x_cons_lock = 5;
    constexpr int rtp_available_lock = 6;
    constexpr int ab_out_prod_lock = 7;
    constexpr int ab_out_cons_lock = 8;
    (void)rtp_available_lock;
#if defined(__chess__)
    uint32_t* pkt_id_ptr = reinterpret_cast<uint32_t*>(y + 14);
#else
    // Peano can assume lock calls cannot observe stores to y + 14 and drop an earlier
    // packet-id write that a later one overwrites. volatile keeps every store.
    volatile uint32_t* pkt_id_ptr = reinterpret_cast<volatile uint32_t*>(y + 14);
#endif
    bf16* x;

    AIE_PERSIST_ZERO static bool is_x_ping = false;

    alignas(aie::vector_decl_align) bfloat16 post_attn_norm_res[MODEL_DIM];

    // w_buffer preserves iron/rms_residual.py's 3 * MODEL_DIM bf16 layout:
    //   [0 .. MODEL_DIM - 1]             : unused padding
    //   [MODEL_DIM .. 2 * MODEL_DIM - 1] : unused padding
    //   [2 * MODEL_DIM .. 3 * MODEL_DIM - 1] : shared_expert_gate.weight
    bf16* w_share_exp_gate = w + 2 * MODEL_DIM;

    for (int layer = 0; layer < LAYER_PERIOD; layer++){
        // =====================================================================
        // Phase 1: Attention (layer == LAYER_PERIOD - 1) or Gated DeltaNet
        // =====================================================================
        if (layer == LAYER_PERIOD - 1) {
            // 1. Receive HC-mixed h_attn_in from host (IT[2].MM2S[0], pkt_id=0)
            //    and broadcast directly to proj_engine (NO rms_norm).
            _lock_acquire(x_cons_lock);
            is_x_ping = !is_x_ping;
            x = is_x_ping ? x_ping : x_pong;
            *pkt_id_ptr = pkt_id_rms_to_proj;
            copy_bf16_to_bf16<MODEL_DIM>(y + 16, x);
            _lock_release(x_prod_lock);
            _lock_release(y_cons_lock, QKV_REPEATS);

            // 2. Receive raw attn_out from aux_mt.OUT (pkt_id=0) and stream
            //    directly to host on IT[2].S2MM[1] (NO residual_add).
            _lock_acquire(x_cons_lock);
            _lock_acquire(y_prod_lock, QKV_REPEATS);
            is_x_ping = !is_x_ping;
            x = is_x_ping ? x_ping : x_pong;
            *pkt_id_ptr = pkt_id_rms_to_it;
            copy_bf16_to_bf16<MODEL_DIM>(y + 16, x);
            _lock_release(x_prod_lock);
            _lock_release(y_cons_lock, 1);
            _lock_acquire(y_prod_lock, 1);
        }
        else {
            // 1. Receive HC-mixed h_attn_in from host (IT[2].MM2S[0], pkt_id=0)
            //    and pass directly to proj_engine (Y_out) and ab_proj (AB_Yout).
            _lock_acquire(x_cons_lock);
            _lock_acquire(ab_out_prod_lock);
            is_x_ping = !is_x_ping;
            x = is_x_ping ? x_ping : x_pong;
            *pkt_id_ptr = pkt_id_rms_to_proj;
            copy_bf16_to_bf16<MODEL_DIM>(y + 16, x);
            copy_bf16_to_bf16<MODEL_DIM>(y_out, x);
            _lock_release(x_prod_lock);
            _lock_release(y_cons_lock, L_QKV_REPEATS);
            _lock_release(ab_out_cons_lock);

            // 2. Receive raw ssm_out from aux_mt.OUT (pkt_id=0) and stream
            //    directly to host on IT[2].S2MM[1] (NO residual_add).
            _lock_acquire(x_cons_lock);
            _lock_acquire(y_prod_lock, L_QKV_REPEATS);
            is_x_ping = !is_x_ping;
            x = is_x_ping ? x_ping : x_pong;
            *pkt_id_ptr = pkt_id_rms_to_it;
            copy_bf16_to_bf16<MODEL_DIM>(y + 16, x);
            _lock_release(x_prod_lock);
            _lock_release(y_cons_lock, 1);
            _lock_acquire(y_prod_lock, 1);
        }

        // =====================================================================
        // Phase 2: MoE sublayer (shared expert + top-8 routed experts)
        // =====================================================================
        // 3. Receive HC-mixed h_mlp_in from host (IT[2].MM2S[0], pkt_id=0) and
        //    w_buffer (3 * MODEL_DIM bf16, w_share_exp_gate at offset 2 * MODEL_DIM).
        _lock_acquire(x_cons_lock);
        _lock_acquire(w_cons_lock);
        is_x_ping = !is_x_ping;
        x = is_x_ping ? x_ping : x_pong;
        copy_bf16_to_bf16<MODEL_DIM>(post_attn_norm_res, x);
        copy_bf16_to_bf16<MODEL_DIM>(y + 16, x);
        _lock_release(x_prod_lock);

        // Send h_mlp_in to glu / router (pkt_id = pkt_id_rms_to_glu = 7)
        *pkt_id_ptr = pkt_id_rms_to_glu;
        _lock_release(y_cons_lock, 1);
        _lock_acquire(y_prod_lock, 1);

        // Broadcast h_mlp_in to proj_engine for shared expert up+gate (pkt_id = 0)
        *pkt_id_ptr = pkt_id_rms_to_proj;
        _lock_release(y_cons_lock, UP_GATE_REPEATS);

        // 4. Receive shared expert down_proj output from aux_mt.OUT (pkt_id=0),
        //    apply sigmoid(h_mlp_in . w_share_exp_gate), and send to glu (pkt_id=7).
        _lock_acquire(x_cons_lock);
        _lock_acquire(y_prod_lock, UP_GATE_REPEATS);
        *pkt_id_ptr = pkt_id_rms_to_glu;
        is_x_ping = !is_x_ping;
        x = is_x_ping ? x_ping : x_pong;
        share_expert_output_gate(
            post_attn_norm_res, w_share_exp_gate, x
        );
        copy_bf16_to_bf16<MODEL_DIM>(y + 16, x);
        _lock_release(w_prod_lock);
        _lock_release(x_prod_lock);
        _lock_release(y_cons_lock, 1);

        // 5. Receive combined mlp_out from glu.D_out (pkt_id=11) and stream
        //    directly to host on IT[2].S2MM[1] (NO residual_add).
        _lock_acquire(x_cons_lock);
        _lock_acquire(y_prod_lock, 1);
        *pkt_id_ptr = pkt_id_rms_to_it;
        is_x_ping = !is_x_ping;
        x = is_x_ping ? x_ping : x_pong;
        copy_bf16_to_bf16<MODEL_DIM>(y + 16, x);
        _lock_release(x_prod_lock);
        _lock_release(y_cons_lock, 1);
        _lock_acquire(y_prod_lock, 1);
    }
}

}
