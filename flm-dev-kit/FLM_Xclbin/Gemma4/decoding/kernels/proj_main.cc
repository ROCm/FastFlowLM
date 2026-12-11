// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.

#include "model_spec.h"
#include "aie_kernel_utils.h"
#include "aie_array_layout.h"
#include "q4_k.h"


constexpr int pkt_id_to_rope     = 1;
constexpr int pkt_id_to_swa_rope = 2;
constexpr int pkt_id_to_rms      = 4;
constexpr int pkt_id_to_glu      = 8;

constexpr int x_prod_lock = 0;
constexpr int x_cons_lock = 1;
constexpr int w_prod_lock = 2;
constexpr int w_cons_lock = 3;
constexpr int y_prod_ping_lock = 4;
constexpr int y_prod_pong_lock = 5;
constexpr int rtp_available_lock = 6;
constexpr int y_cons_ping_lock = 7;
constexpr int y_cons_pong_lock = 8;
// phase 1: qkv proj, D -> (D + D // 2) to RoPE
// phase 2: o_proj, D -> D to rms_residual
// phase 3: up/gate proj, D -> D * 8 to MT_GLU
// phase 4: down proj, D * 4 -> D, to rms_residual
// phase 4 is special, do not clear y to zero
bool is_y_ping = false;
bool is_w_ping = false;
bool is_x_ping = false;

#ifdef ENABLE_LORA
#ifdef DOUBLE_WIDE_MLP
#error "ENABLE_LORA in proj_main.cc does not support DOUBLE_WIDE_MLP"
#endif
namespace {
constexpr int kLoraBitQ = 0;
constexpr int kLoraBitK = 1;
constexpr int kLoraBitV = 2;
constexpr int kLoraBitO = 3;
constexpr int kLoraBitGate = 4;
constexpr int kLoraBitUp = 5;
constexpr int kLoraBitDown = 6;

constexpr int kLoraPhaseQkv = 0;
constexpr int kLoraPhaseO = 1;
constexpr int kLoraPhaseUpGate = 2;
constexpr int kLoraPhaseDown = 3;

// Holds up to 9 leftover 256-bf16 B blocks from the current 10-block packet.
alignas(aie::vector_decl_align) static bf16 lora_b_cache[9 * 256];

static inline void lora_b_add(
    const bf16* restrict b_ptr,
    const bf16* restrict latent,
    float* restrict y_acc,
    int rank_blocks
) {
    aie::accum<accfloat, 16> acc0, acc1;
    acc0.from_vector(aie::load_v<16>(y_acc));
    acc1.from_vector(aie::load_v<16>(y_acc + 16));
    const int rank = rank_blocks * 8;
    AIE_PREPARE_FOR_PIPELINING
    AIE_LOOP_MIN_ITERATION_COUNT(8)
    for (int r = 0; r < rank; r++) {
        const bf16 lr = latent[r];
        aie::vector<bf16, 16> b0 = aie::load_v<16>(b_ptr);
        aie::vector<bf16, 16> b1 = aie::load_v<16>(b_ptr + 16);
        acc0 = aie::mac(acc0, b0, lr);
        acc1 = aie::mac(acc1, b1, lr);
        b_ptr += 32;
    }
    aie::store_v(y_acc, acc0.template to_vector<float>());
    aie::store_v(y_acc + 16, acc1.template to_vector<float>());
}
} // namespace
#endif

// template<int M, int K>
void linear_proj_iD(
    int M, int K,
    bf16 * x_ping,
    bf16 * x_pong,
    q4k_block_t * w_ping,
    q4k_block_t * w_pong,
    bf16 * y_ping,
    bf16 * y_pong,
    float* y_acc,
    bf16 * b_col_reduce_add,
    const int32_t send_x_output,
    const uint32 pkt_id
#ifdef ENABLE_LORA
    , int lora_phase,
    int lora_q_rounds,
    int lora_kv_rounds,
    int lora_rank_blocks,
    int lora_enable_mask
#endif
) {

    constexpr int m = Q4NX_ROW_BLOCK_SIZE;
    constexpr int k = Q4NX_COL_BLOCK_SIZE;
    

    uint32* pkt_id_ping = reinterpret_cast<uint32*>(y_ping + 14);
    uint32* pkt_id_pong = reinterpret_cast<uint32*>(y_pong + 14);

#ifdef ENABLE_LORA
    alignas(aie::vector_decl_align) bf16 latent_buf[2][64];
    constexpr int kBBlocksPerPkt = 10; // 10 * 256 = 2560 bf16 = W_BLOCK_SIZE
    int b_avail = 0; // remaining cached 256-bf16 blocks in lora_b_cache
    int b_rd = 0;    // read index within lora_b_cache
#endif

    for (int i = 0; i < M / m; i++) {
        zero_vectorized<float, m>(y_acc);
        for (int j = 0; j < K / k; j++) {
            is_w_ping = !is_w_ping;
            is_x_ping = !is_x_ping;

            q4k_block_t* w_using = is_w_ping ? w_ping : w_pong;
            bf16* x_using = is_x_ping ? x_ping : x_pong;
            _lock_acquire(w_cons_lock);
            _lock_acquire(x_cons_lock);
            #ifndef Q4_0
            bf16* b_col_reduce_add_ptr = b_col_reduce_add + j *(k/32);
            // special logic for i == 0, avoid recompute if it is repeat.
            if(i == 0){
                // fill the b_col_reduce_add
                AIE_PREPARE_FOR_PIPELINING
                AIE_LOOP_UNROLL_FULL
                for(int l = 0; l < k / 32; l++)AIE_LOOP_FLATTEN{
                    *(b_col_reduce_add_ptr + l) = bf16(aie::reduce_add(aie::load_v<32>(x_using + 32*l)));
                }
            }
            _qmm_q4k_bf16<m, k>(w_using, x_using, y_acc, b_col_reduce_add_ptr);
            #else
            _qmm_q4k_bf16<m, k>(w_using, x_using, y_acc);
            #endif
            _lock_release(w_prod_lock);
            _lock_release(x_prod_lock);
        }

#ifdef ENABLE_LORA
        if (lora_rank_blocks > 0) {
            int proj_bit = 0;
            bool is_first_round = false;
            int latent_slot = 0;
            if (lora_phase == kLoraPhaseQkv) {
                if (i < lora_q_rounds) {
                    proj_bit = kLoraBitQ;
                    is_first_round = (i == 0);
                } else if (i < lora_q_rounds + lora_kv_rounds) {
                    proj_bit = kLoraBitK;
                    is_first_round = (i == lora_q_rounds);
                } else {
                    proj_bit = kLoraBitV;
                    is_first_round = (i == lora_q_rounds + lora_kv_rounds);
                }
            } else if (lora_phase == kLoraPhaseO) {
                proj_bit = kLoraBitO;
                is_first_round = (i == 0);
            } else if (lora_phase == kLoraPhaseUpGate) {
                if ((i & 1) == 0) {
                    proj_bit = kLoraBitUp;
                    is_first_round = (i == 0);
                    latent_slot = 0;
                } else {
                    proj_bit = kLoraBitGate;
                    is_first_round = (i == 1);
                    latent_slot = 1;
                }
            } else {
                proj_bit = kLoraBitDown;
                is_first_round = (i == 0);
            }

            if ((lora_enable_mask & (1 << proj_bit)) != 0) {
                if (is_first_round) {
                    is_x_ping = !is_x_ping;
                    bf16* x_using = is_x_ping ? x_ping : x_pong;
                    _lock_acquire(x_cons_lock);
                    const int rank = lora_rank_blocks * 8;
                    for (int r = 0; r < rank; r += 8) {
                        aie::store_v(latent_buf[latent_slot] + r, aie::load_v<8>(x_using + r));
                    }
                    _lock_release(x_prod_lock);
                }

                int done_rb = 0;
                if (b_avail > 0) {
                    const int take = (b_avail < lora_rank_blocks) ? b_avail : lora_rank_blocks;
                    lora_b_add(lora_b_cache + b_rd * 256, latent_buf[latent_slot], y_acc, take);
                    b_rd += take;
                    b_avail -= take;
                    done_rb = take;
                }
                if (done_rb < lora_rank_blocks) {
                    const int need = lora_rank_blocks - done_rb;
                    is_w_ping = !is_w_ping;
                    const bf16* b_raw = reinterpret_cast<const bf16*>(is_w_ping ? w_ping : w_pong);
                    _lock_acquire(w_cons_lock);
                    lora_b_add(b_raw, latent_buf[latent_slot] + done_rb * 8, y_acc, need);
                    const int rem = kBBlocksPerPkt - need;
                    const int copy_elems = rem * 256;
                    for (int c = 0; c < copy_elems; c += 32) {
                        aie::store_v(lora_b_cache + c, aie::load_v<32>(b_raw + need * 256 + c));
                    }
                    _lock_release(w_prod_lock);
                    b_rd = 0;
                    b_avail = rem;
                }
            }
        }
#endif
        is_y_ping = !is_y_ping;


        if(send_x_output != 0){
            uint32* pkt_id_using = is_y_ping ? pkt_id_ping : pkt_id_pong;
            bf16* y_using = is_y_ping ? y_ping : y_pong;
            *pkt_id_using = pkt_id;
            if (is_y_ping) {
                _lock_acquire(y_prod_ping_lock);
            }
            else{
                _lock_acquire(y_prod_pong_lock);
            }
            copy_float_to_bf16<m>(y_using + 16, y_acc);
            if (is_y_ping) {
                _lock_release(y_cons_ping_lock);
            }
            else {
                _lock_release(y_cons_pong_lock);
            }
        }else{

            bf16* y_using = is_y_ping ? y_ping : y_pong;
            if (is_y_ping) {
                _down_lock_acquire(y_prod_ping_lock);
            }
            else {
                _down_lock_acquire(y_prod_pong_lock);
            }
            copy_float_to_bf16<m>(y_using + 16+m, y_acc); // offset of 16+m, 16 for packed_it
            if (is_y_ping) {
                _down_lock_release(y_cons_ping_lock);
            }
            else {
                _down_lock_release(y_cons_pong_lock);
            }

        }

    }
}


extern "C" {
    
void proj_main(
    bf16 * y_ping,
    q4k_block_t * w_ping,
    bf16 * x_ping,
    bf16 * y_pong,
    q4k_block_t * w_pong,
    bf16 * x_pong,
    int* IS_SWA,
    int* SKIP_KV,
    int send_x_output
)
{
    alignas(aie::vector_decl_align) float  y_acc[Q4NX_ROW_BLOCK_SIZE];
    #ifdef DOUBLE_WIDE_MLP
    alignas(aie::vector_decl_align) bfloat16 b_col_reduce_add[2 * INTERMEDIATE_SIZE / Q4NX_GROUP_SIZE];
    #else
    alignas(aie::vector_decl_align) bfloat16 b_col_reduce_add[INTERMEDIATE_SIZE / Q4NX_GROUP_SIZE];
    #endif

    _lock_acquire(rtp_available_lock);
#ifdef ENABLE_LORA
    const int lora_rank_blocks = IS_SWA[1];
    const int lora_enable_mask = IS_SWA[2];
    if (IS_SWA[0]) {
        constexpr int swa_q_rounds = SWA_DQ / M_PER_ROUND;
        constexpr int swa_kv_rounds = SWA_DK / M_PER_ROUND;
        if (SKIP_KV[0] == 0) {
            static_assert((SWA_DQ + SWA_DK + SWA_DV) % (MVM_CORES * Q4NX_ROW_BLOCK_SIZE) == 0, "M must be divisible by MVM_CORES");
            linear_proj_iD((SWA_DQ + SWA_DK + SWA_DV) / MVM_CORES, MODEL_DIM, x_ping, x_pong, w_ping, w_pong, y_ping, y_pong, y_acc, b_col_reduce_add, send_x_output, pkt_id_to_swa_rope,
                           kLoraPhaseQkv, swa_q_rounds, swa_kv_rounds, lora_rank_blocks, lora_enable_mask);
        } else {
            static_assert(SWA_DQ % (MVM_CORES * Q4NX_ROW_BLOCK_SIZE) == 0, "M must be divisible by MVM_CORES");
            linear_proj_iD(SWA_DQ / MVM_CORES, MODEL_DIM, x_ping, x_pong, w_ping, w_pong, y_ping, y_pong, y_acc, b_col_reduce_add, send_x_output, pkt_id_to_swa_rope,
                           kLoraPhaseQkv, swa_q_rounds, 0, lora_rank_blocks, lora_enable_mask);
        }
        linear_proj_iD(MODEL_DIM / MVM_CORES, SWA_DQ, x_ping, x_pong, w_ping, w_pong, y_ping, y_pong, y_acc, b_col_reduce_add, send_x_output, pkt_id_to_rms,
                       kLoraPhaseO, 0, 0, lora_rank_blocks, lora_enable_mask);
    } else {
        constexpr int q_rounds = DQ / M_PER_ROUND;
        constexpr int kv_rounds = DK / M_PER_ROUND;
        if (SKIP_KV[0] == 0) {
            static_assert((DQ + DK + DV) % (MVM_CORES * Q4NX_ROW_BLOCK_SIZE) == 0, "M must be divisible by MVM_CORES");
            linear_proj_iD((DQ + DK + DV) / MVM_CORES, MODEL_DIM, x_ping, x_pong, w_ping, w_pong, y_ping, y_pong, y_acc, b_col_reduce_add, send_x_output, pkt_id_to_rope,
                           kLoraPhaseQkv, q_rounds, kv_rounds, lora_rank_blocks, lora_enable_mask);
        } else {
            static_assert(DQ % (MVM_CORES * Q4NX_ROW_BLOCK_SIZE) == 0, "M must be divisible by MVM_CORES");
            linear_proj_iD(DQ / MVM_CORES, MODEL_DIM, x_ping, x_pong, w_ping, w_pong, y_ping, y_pong, y_acc, b_col_reduce_add, send_x_output, pkt_id_to_rope,
                           kLoraPhaseQkv, q_rounds, 0, lora_rank_blocks, lora_enable_mask);
        }
        linear_proj_iD(MODEL_DIM / MVM_CORES, DQ, x_ping, x_pong, w_ping, w_pong, y_ping, y_pong, y_acc, b_col_reduce_add, send_x_output, pkt_id_to_rms,
                       kLoraPhaseO, 0, 0, lora_rank_blocks, lora_enable_mask);
    }
    linear_proj_iD(2 * INTERMEDIATE_SIZE / MVM_CORES, MODEL_DIM, x_ping, x_pong, w_ping, w_pong, y_ping, y_pong, y_acc, b_col_reduce_add, send_x_output, pkt_id_to_glu,
                   kLoraPhaseUpGate, 0, 0, lora_rank_blocks, lora_enable_mask);
    linear_proj_iD(MODEL_DIM / MVM_CORES, INTERMEDIATE_SIZE, x_ping, x_pong, w_ping, w_pong, y_ping, y_pong, y_acc, b_col_reduce_add, send_x_output, pkt_id_to_rms,
                   kLoraPhaseDown, 0, 0, lora_rank_blocks, lora_enable_mask);
#else
    if (IS_SWA[0]) {
        // phase 1: qkv proj, D -> (D + D / 2) to RoPE
        if (SKIP_KV[0] == 0) {
            static_assert((SWA_DQ + SWA_DK + SWA_DV) % (MVM_CORES * Q4NX_ROW_BLOCK_SIZE) == 0, "M must be divisible by MVM_CORES");
            linear_proj_iD((SWA_DQ + SWA_DK + SWA_DV) / MVM_CORES, MODEL_DIM, x_ping, x_pong, w_ping, w_pong, y_ping, y_pong, y_acc, b_col_reduce_add, send_x_output, pkt_id_to_swa_rope);
        }
        else{
            // if skip kv, only compute q_proj
            static_assert(SWA_DQ % (MVM_CORES * Q4NX_ROW_BLOCK_SIZE) == 0, "M must be divisible by MVM_CORES");
            linear_proj_iD(SWA_DQ / MVM_CORES, MODEL_DIM, x_ping, x_pong, w_ping, w_pong, y_ping, y_pong, y_acc, b_col_reduce_add, send_x_output, pkt_id_to_swa_rope);
        }
        
        linear_proj_iD(MODEL_DIM / MVM_CORES, SWA_DQ, x_ping, x_pong, w_ping, w_pong, y_ping, y_pong, y_acc, b_col_reduce_add, send_x_output, pkt_id_to_rms);
    }
    else {
        // phase 1: qkv proj, D -> (D + D / 2) to RoPE
        if (SKIP_KV[0] == 0) {
            static_assert((DQ + DK + DV) % (MVM_CORES * Q4NX_ROW_BLOCK_SIZE) == 0, "M must be divisible by MVM_CORES");
            linear_proj_iD((DQ + DK + DV) / MVM_CORES, MODEL_DIM, x_ping, x_pong, w_ping, w_pong, y_ping, y_pong, y_acc, b_col_reduce_add, send_x_output, pkt_id_to_rope);
        }
        else{
            // if skip kv, only compute q_proj
            static_assert(DQ % (MVM_CORES * Q4NX_ROW_BLOCK_SIZE) == 0, "M must be divisible by MVM_CORES");
            linear_proj_iD(DQ / MVM_CORES, MODEL_DIM, x_ping, x_pong, w_ping, w_pong, y_ping, y_pong, y_acc, b_col_reduce_add, send_x_output, pkt_id_to_rope);
        }

        linear_proj_iD(MODEL_DIM / MVM_CORES, DQ, x_ping, x_pong, w_ping, w_pong, y_ping, y_pong, y_acc, b_col_reduce_add, send_x_output, pkt_id_to_rms);
    }
    #ifdef DOUBLE_WIDE_MLP
    if (SKIP_KV[0]) {
        // This part is not related with the Layer Type
        // // phase 3: up/gate proj
        linear_proj_iD(4 * INTERMEDIATE_SIZE / MVM_CORES, MODEL_DIM, x_ping, x_pong, w_ping, w_pong, y_ping, y_pong, y_acc, b_col_reduce_add, send_x_output, pkt_id_to_glu);

        // // phase 4.1 down-> 4D -> D, first D -> D
        linear_proj_iD(MODEL_DIM / MVM_CORES, 2 * INTERMEDIATE_SIZE, x_ping, x_pong, w_ping, w_pong, y_ping, y_pong, y_acc, b_col_reduce_add, send_x_output, pkt_id_to_rms);
    }
    else {
        // This part is not related with the Layer Type
        // // phase 3: up/gate proj
        linear_proj_iD(2 * INTERMEDIATE_SIZE / MVM_CORES, MODEL_DIM, x_ping, x_pong, w_ping, w_pong, y_ping, y_pong, y_acc, b_col_reduce_add, send_x_output, pkt_id_to_glu);

        // // phase 4.1 down-> 4D -> D, first D -> D
        linear_proj_iD(MODEL_DIM / MVM_CORES, INTERMEDIATE_SIZE, x_ping, x_pong, w_ping, w_pong, y_ping, y_pong, y_acc, b_col_reduce_add, send_x_output, pkt_id_to_rms);
    }
    #else
    linear_proj_iD(2 * INTERMEDIATE_SIZE / MVM_CORES, MODEL_DIM, x_ping, x_pong, w_ping, w_pong, y_ping, y_pong, y_acc, b_col_reduce_add, send_x_output, pkt_id_to_glu);

    // // phase 4.1 down-> 4D -> D, first D -> D
    linear_proj_iD(MODEL_DIM / MVM_CORES, INTERMEDIATE_SIZE, x_ping, x_pong, w_ping, w_pong, y_ping, y_pong, y_acc, b_col_reduce_add, send_x_output, pkt_id_to_rms);
    #endif
#endif
}


}