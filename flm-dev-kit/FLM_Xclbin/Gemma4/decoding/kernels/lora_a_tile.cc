// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.

#include "model_spec.h"
#include "aie_kernel_utils.h"
#include "aie_array_layout.h"

#ifdef DOUBLE_WIDE_MLP
#error "lora_a_tile.cc does not support DOUBLE_WIDE_MLP"
#endif

namespace {

constexpr int x_prod_lock = 0;
constexpr int x_cons_lock = 1;
constexpr int a_prod_lock = 2;
constexpr int a_cons_lock = 3;
constexpr int out_prod_lock = 4;
constexpr int out_cons_lock = 5;
constexpr int rtp_available_lock = 6;
constexpr int hi_prod_lock = 7;
constexpr int hi_cons_lock = 8;

constexpr int kXSlice = Q4NX_COL_BLOCK_SIZE; // 256
constexpr int kMaxHalfRank = 32;

// Projection enable bit positions matching fastflowlm_lora manifest projections[].
constexpr int kBitQ = 0;
constexpr int kBitK = 1;
constexpr int kBitV = 2;
constexpr int kBitO = 3;
constexpr int kBitGate = 4;
constexpr int kBitUp = 5;
constexpr int kBitDown = 6;

AIE_PERSIST_ZERO static bool is_x_ping = false;
AIE_PERSIST_ZERO static bool is_a_ping = false;
AIE_PERSIST_ZERO static bool is_out_ping = false;

static inline void accumulate_a_block(
    const bf16* restrict a_ptr,
    const bf16* restrict x_ptr,
    float* restrict acc_out
) {
    // a_ptr holds [256, 8] BF16 (K-major). Accumulate even/odd K pairs into 16 lanes, then sum halves.
    aie::accum<accfloat, 16> acc16 = aie::zeros<accfloat, 16>();
    for (int outer = 0; outer < kXSlice; outer += 32) {
        aie::vector<bf16, 32> x_chunk = aie::load_v<32>(x_ptr + outer);
        const bf16* a_chunk = a_ptr + outer * 8;
        AIE_PREPARE_FOR_PIPELINING
        AIE_LOOP_RANGE(16, 16)
        for (int t = 0; t < 32; t += 2) {
            aie::vector<bf16, 16> a_v = aie::load_v<16>(a_chunk + t * 8);
            aie::vector<bf16, 8> x0 = aie::broadcast<bf16, 8>(x_chunk[t]);
            aie::vector<bf16, 8> x1 = aie::broadcast<bf16, 8>(x_chunk[t + 1]);
            acc16 = aie::mac(acc16, a_v, aie::concat(x0, x1));
        }
    }
    aie::vector<float, 16> v16 = acc16.template to_vector<float>();
    aie::vector<float, 8> sum8 = aie::add(v16.template extract<8>(0), v16.template extract<8>(1));
    aie::vector<float, 8> cur8 = aie::load_v<8>(acc_out);
    aie::store_v(acc_out, aie::add(cur8, sum8));
}

static inline void run_phase(
    bf16* x_in_0,
    bf16* x_in_1,
    bf16* a_in_0,
    bf16* a_in_1,
    bf16* x_out_0,
    bf16* x_out_1,
    bf16* shared_latent,
    int k_slices,
    int repeats,
    int r0,
    int r1,
    int r2,
    int rank_blocks,
    int is_helper
) {
    alignas(aie::vector_decl_align) float latent_acc[kMaxHalfRank];
    const int rb_lo = (rank_blocks + 1) >> 1;
    const int rb_hi = rank_blocks - rb_lo;
    const int my_rb = is_helper ? rb_hi : rb_lo;

    for (int i = 0; i < repeats; i++) {
        const bool compute_round = (rank_blocks > 0) && (i == r0 || i == r1 || i == r2);
        const bool compute_my_a = compute_round && (my_rb > 0);
        if (compute_my_a) {
            zero_vectorized<float, kMaxHalfRank>(latent_acc);
        }

        for (int j = 0; j < k_slices; j++) {
            is_x_ping = !is_x_ping;
            bf16* x_using = is_x_ping ? x_in_0 : x_in_1;
            _lock_acquire(x_cons_lock);

            if (!is_helper) {
                // Primary forwards x immediately so the 16 proj_tiles stay overlapped with A*x.
                is_out_ping = !is_out_ping;
                bf16* out_using = is_out_ping ? x_out_0 : x_out_1;
                _lock_acquire(out_prod_lock);
#if defined(__chess__)
                memcpy(out_using, x_using, kXSlice * sizeof(bf16));
#else
                copy_vectorized<bf16, kXSlice>(out_using, x_using);
#endif
                _lock_release(out_cons_lock);
            }

            if (compute_my_a) {
                for (int b = 0; b < my_rb; b++) {
                    is_a_ping = !is_a_ping;
                    bf16* a_using = is_a_ping ? a_in_0 : a_in_1;
                    _lock_acquire(a_cons_lock);
                    accumulate_a_block(a_using, x_using, latent_acc + b * 8);
                    _lock_release(a_prod_lock);
                }
            }

            _lock_release(x_prod_lock);
        }

        if (compute_round) {
            if (is_helper) {
                if (rb_hi > 0) {
                    _down_lock_acquire(hi_prod_lock);
                    const int hi_rank = rb_hi * 8;
                    for (int r = 0; r < hi_rank; r += 8) {
                        aie::accum<accfloat, 8> c;
                        c.from_vector(aie::load_v<8>(latent_acc + r));
                        aie::store_v(shared_latent + r, c.template to_vector<bf16>());
                    }
                    _down_lock_release(hi_cons_lock);
                }
            } else {
                is_out_ping = !is_out_ping;
                bf16* out_using = is_out_ping ? x_out_0 : x_out_1;
                _lock_acquire(out_prod_lock);
                const int lo_rank = rb_lo * 8;
                for (int r = 0; r < lo_rank; r += 8) {
                    aie::accum<accfloat, 8> c;
                    c.from_vector(aie::load_v<8>(latent_acc + r));
                    aie::store_v(out_using + r, c.template to_vector<bf16>());
                }
                if (rb_hi > 0) {
                    _lock_acquire(hi_cons_lock);
                    const int hi_rank = rb_hi * 8;
                    for (int r = 0; r < hi_rank; r += 8) {
                        aie::store_v(out_using + lo_rank + r, aie::load_v<8>(shared_latent + r));
                    }
                    _lock_release(hi_prod_lock);
                }
                _lock_release(out_cons_lock);
            }
        }
    }
}

} // namespace

extern "C" {

void lora_a_main(
    bf16* x_in_0,
    bf16* x_in_1,
    bf16* a_in_0,
    bf16* a_in_1,
    bf16* x_out_0,
    bf16* x_out_1,
    bf16* shared_latent,
    int* cfg,
    int is_helper
) {
    _lock_acquire(rtp_available_lock);
    const int is_swa = cfg[0];
    const int is_skip = cfg[1];
    const int rank_blocks = cfg[2];
    const int mask = cfg[3];

    const bool q_en = (mask & (1 << kBitQ)) != 0;
    const bool k_en = !is_skip && ((mask & (1 << kBitK)) != 0);
    const bool v_en = !is_skip && ((mask & (1 << kBitV)) != 0);
    const bool o_en = (mask & (1 << kBitO)) != 0;
    const bool gate_en = (mask & (1 << kBitGate)) != 0;
    const bool up_en = (mask & (1 << kBitUp)) != 0;
    const bool down_en = (mask & (1 << kBitDown)) != 0;

    // Phase 1: QKV
    if (is_swa) {
        const int q_rounds = SWA_DQ / M_PER_ROUND;
        const int kv_rounds = SWA_DK / M_PER_ROUND;
        const int repeats = is_skip ? SWA_Q_REPEATS : SWA_QKV_REPEATS;
        run_phase(
            x_in_0, x_in_1, a_in_0, a_in_1, x_out_0, x_out_1, shared_latent,
            MODEL_DIM / kXSlice, repeats,
            q_en ? 0 : -1,
            k_en ? q_rounds : -1,
            v_en ? (q_rounds + kv_rounds) : -1,
            rank_blocks, is_helper
        );
        // Phase 2: O
        run_phase(
            x_in_0, x_in_1, a_in_0, a_in_1, x_out_0, x_out_1, shared_latent,
            SWA_DQ / kXSlice, O_DOWN_REPEATS,
            o_en ? 0 : -1, -1, -1,
            rank_blocks, is_helper
        );
    } else {
        const int q_rounds = DQ / M_PER_ROUND;
        const int kv_rounds = DK / M_PER_ROUND;
        const int repeats = is_skip ? Q_REPEATS : QKV_REPEATS;
        run_phase(
            x_in_0, x_in_1, a_in_0, a_in_1, x_out_0, x_out_1, shared_latent,
            MODEL_DIM / kXSlice, repeats,
            q_en ? 0 : -1,
            k_en ? q_rounds : -1,
            v_en ? (q_rounds + kv_rounds) : -1,
            rank_blocks, is_helper
        );
        // Phase 2: O
        run_phase(
            x_in_0, x_in_1, a_in_0, a_in_1, x_out_0, x_out_1, shared_latent,
            DQ / kXSlice, O_DOWN_REPEATS,
            o_en ? 0 : -1, -1, -1,
            rank_blocks, is_helper
        );
    }

    // Phase 3: Up (even rounds) + Gate (odd rounds)
    run_phase(
        x_in_0, x_in_1, a_in_0, a_in_1, x_out_0, x_out_1, shared_latent,
        MODEL_DIM / kXSlice, UP_GATE_REPEATS,
        up_en ? 0 : -1,
        gate_en ? 1 : -1,
        -1,
        rank_blocks, is_helper
    );

    // Phase 4: Down
    run_phase(
        x_in_0, x_in_1, a_in_0, a_in_1, x_out_0, x_out_1, shared_latent,
        INTERMEDIATE_SIZE / kXSlice, O_DOWN_REPEATS,
        down_en ? 0 : -1, -1, -1,
        rank_blocks, is_helper
    );
}

}
