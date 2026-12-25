// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#pragma once
#include <cstdint>
#include "aie_kernel_utils.h"
#include "q4_core.h"
#include "moe_layout.h"

namespace q4m_moe {

template <bool EVEN>
static inline __attribute__((always_inline)) void qw_acquire(int lock_id) {
    if constexpr (EVEN) _lock_acquire(lock_id, 1);
    else _down_lock_acquire(lock_id, 1);
}

template <bool EVEN>
static inline __attribute__((always_inline)) void qw_release(int lock_id) {
    if constexpr (EVEN) _lock_release(lock_id, 1);
    else _down_lock_release(lock_id, 1);
}

template <bool EVEN>
static inline __attribute__((always_inline)) void pair_barrier() {
    if constexpr (EVEN) {
        _up_lock_release(L_SYNC, 1);
        _lock_acquire(L_SYNC, 1);
    } else {
        _down_lock_release(L_SYNC, 1);
        _lock_acquire(L_SYNC, 1);
    }
}

#define MOE_MAC22_STEP(px, sx, pw, sw, c00, c01, c10, c11, DO_FILL) \
    do {                                                            \
        if (DO_FILL) {                                              \
            ::fifo_ld_fill(px, sx);                                 \
            ::fifo_ld_fill(pw, sw);                                 \
        }                                                           \
        v64bfp16ebs8 a0 = ::fifo_ld_pop(px, sx);                    \
        v64bfp16ebs8 b0 = ::fifo_ld_pop(pw, sw);                    \
        v64bfp16ebs8 a1 = ::fifo_ld_pop(px, sx);                    \
        v64bfp16ebs8 b1 = ::fifo_ld_pop(pw, sw);                    \
        c00 = ::mac_8x8_8x8T(a0, b0, c00);                          \
        c01 = ::mac_8x8_8x8T(a0, b1, c01);                          \
        c10 = ::mac_8x8_8x8T(a1, b0, c10);                          \
        c11 = ::mac_8x8_8x8T(a1, b1, c11);                          \
    } while (0)

#define MOE_MAC22_STEP4(px, sx, pw, sw, c00, c01, c10, c11) \
    do {                                                    \
        MOE_MAC22_STEP(px, sx, pw, sw, c00, c01, c10, c11, 1); \
        MOE_MAC22_STEP(px, sx, pw, sw, c00, c01, c10, c11, 0); \
        MOE_MAC22_STEP(px, sx, pw, sw, c00, c01, c10, c11, 0); \
        MOE_MAC22_STEP(px, sx, pw, sw, c00, c01, c10, c11, 0); \
    } while (0)

// Two 8-row x 16-col quarter-matmuls (2x2 outer product) over 256 k (32 k8 blocks), bf16 acc16 between k slices.
// Uses manual fifo_ld_fill / fifo_ld_pop (1 vld.fill.512 per 8 vld.pop.576) + postpipeliner for II=4.
template <bool FIRST>
static __attribute__((noinline)) void mm_pair(
    bf16* __restrict ym0,
    const bfp16ebs8* __restrict x_ptr,
    const bfp16ebs8* __restrict w) {
    bf16* __restrict ym1 = ym0 + 512;
    aie::accum<accfloat, 64> c00, c01, c10, c11;
    v64bfp16ebs8_unaligned* px = (v64bfp16ebs8_unaligned*)x_ptr;
    v64bfp16ebs8_unaligned* pw = (v64bfp16ebs8_unaligned*)w;
    fifo_state_t sx, sw;
    ::fifo_ld_reset(px, sx);
    ::fifo_ld_reset(pw, sw);

    if constexpr (FIRST) {
        v64bfp16ebs8 a0 = ::fifo_ld_pop(px, sx);
        v64bfp16ebs8 b0 = ::fifo_ld_pop(pw, sw);
        v64bfp16ebs8 a1 = ::fifo_ld_pop(px, sx);
        v64bfp16ebs8 b1 = ::fifo_ld_pop(pw, sw);
        c00 = ::mul_8x8_8x8T(a0, b0);
        c01 = ::mul_8x8_8x8T(a0, b1);
        c10 = ::mul_8x8_8x8T(a1, b0);
        c11 = ::mul_8x8_8x8T(a1, b1);
    } else {
        c00 = aie::accum<accfloat, 64>(aie::load_v<64>(ym0));
        c01 = aie::accum<accfloat, 64>(aie::load_v<64>(ym0 + 64));
        c10 = aie::accum<accfloat, 64>(aie::load_v<64>(ym1));
        c11 = aie::accum<accfloat, 64>(aie::load_v<64>(ym1 + 64));
        MOE_MAC22_STEP(px, sx, pw, sw, c00, c01, c10, c11, 0);
    }
    MOE_MAC22_STEP(px, sx, pw, sw, c00, c01, c10, c11, 0);
    MOE_MAC22_STEP(px, sx, pw, sw, c00, c01, c10, c11, 0);
    MOE_MAC22_STEP(px, sx, pw, sw, c00, c01, c10, c11, 0);

    #pragma clang loop unroll(disable)
    AIE_LOOP_RANGE(7, 7)
    for (int k = 0; k < 7; k++) {
        MOE_MAC22_STEP4(px, sx, pw, sw, c00, c01, c10, c11);
    }
    aie::store_v(ym0, c00.template to_vector<bf16>());
    aie::store_v(ym0 + 64, c01.template to_vector<bf16>());
    aie::store_v(ym1, c10.template to_vector<bf16>());
    aie::store_v(ym1 + 64, c11.template to_vector<bf16>());
}

template <bool EVEN, bool FIRST>
static inline void mm_m16_pair(
    bf16* __restrict ym0,
    bf16* __restrict ym1,
    const bfp16ebs8* __restrict x_ptr,
    const bfp16ebs8* __restrict my_w0,
    const bfp16ebs8* __restrict my_w1,
    const bfp16ebs8* __restrict other_w0,
    const bfp16ebs8* __restrict other_w1) {
    (void)ym1;
    constexpr int MY_OFF = EVEN ? 0 : 128;
    constexpr int OTHER_OFF = EVEN ? 128 : 0;
    mm_pair<FIRST>(ym0 + MY_OFF, x_ptr, my_w0);
    mm_pair<FIRST>(ym0 + MY_OFF + 256, x_ptr, my_w1);
    mm_pair<FIRST>(ym0 + OTHER_OFF, x_ptr, other_w0);
    mm_pair<FIRST>(ym0 + OTHER_OFF + 256, x_ptr, other_w1);
}

// Accurate bf16 SwiGLU epilogue (identical to prefill_overlay's glu_chunk_aie):
// gate = acc[0..255], up = acc[256..511] -> out[0..255] = silu(gate) * up.
static __attribute__((noinline)) void glu_chunk_aie(
    const bf16* __restrict acc, bf16* __restrict out) {
    constexpr int V = 64;
    using vbf = aie::vector<bf16, V>;
    using vacc = aie::accum<accfloat, V>;
    const vbf zero = aie::zeros<bf16, V>();
    const vbf one = aie::broadcast<bf16, V>(1.0f);
    const vbf log2e_hi_p = aie::broadcast<bf16, V>(1.4453125f);
    const vbf log2e_hi_n = aie::broadcast<bf16, V>(-1.4453125f);
    const vbf log2e_lo_p = aie::broadcast<bf16, V>(-0.00261746f);
    const vbf log2e_lo_n = aie::broadcast<bf16, V>(0.00261746f);
    const vbf r0_slope = aie::broadcast<bf16, V>(-8.0f / 17.0f);
    vacc r0_base, ones;
    r0_base.from_vector(aie::broadcast<float, V>(16.0f / 17.0f));
    ones.from_vector(aie::broadcast<float, V>(1.0f));
    for (int t = 0; t < 4; t++) {
        const vbf gate = aie::load_v<V>(acc + t * V);
        const vbf up = aie::load_v<V>(acc + (t + 4) * V);
        const auto neg = aie::lt(gate, zero);
        const vbf c_hi = aie::select(log2e_hi_n, log2e_hi_p, neg);
        const vbf c_lo = aie::select(log2e_lo_n, log2e_lo_p, neg);
        const vacc x = aie::mac(aie::mul(gate, c_hi), gate, c_lo);
        const vbf e = aie::exp2<bf16>(x.template to_vector<float>());
        vbf r = aie::mac(r0_base, e, r0_slope).template to_vector<bf16>();
        for (int it = 0; it < 2; it++) {
            const vbf d = aie::msc(aie::msc(ones, r, one), e, r).template to_vector<bf16>();
            vacc rr;
            rr.from_vector(r);
            r = aie::mac(rr, r, d).template to_vector<bf16>();
        }
        const vbf num = aie::select(one, e, neg);
        const vbf sig = aie::mul(num, r).template to_vector<bf16>();
        const vbf ug = aie::mul(up, gate).template to_vector<bf16>();
        aie::store_v(out + t * V, aie::mul(ug, sig).template to_vector<bf16>());
    }
}

static __attribute__((noinline)) void pack_h_chunk(bf16* __restrict scr, bfp16ebs8* __restrict dst) {
    q4_unzip_pair(scr);
    q4_unzip_pair(scr + 128);
    aie::block_vector_output_buffer_stream<bfp16ebs8, 64> h_out(dst);
    for (int t = 0; t < 4; t++) {
        h_out << ::to_v64bfp16ebs8(aie::accum<accfloat, 64>(aie::load_v<64>(scr + t * 64)));
    }
}

static __attribute__((noinline)) void pack_y_half(const bf16* __restrict ym, bf16* __restrict dst) {
    for (int t = 0; t < 8; t++) {
        aie::store_v(dst + t * 64, aie::load_v<64>(ym + t * 64));
    }
    q4_unzip_pair(dst);
    q4_unzip_pair(dst + 128);
    q4_unzip_pair(dst + 256);
    q4_unzip_pair(dst + 384);
}

template <bool EVEN>
static inline __attribute__((always_inline)) void run_expert(
    uint8* __restrict my_arena,
    uint8* __restrict other_arena,
    int M16) {
    constexpr int H = EVEN ? 0 : 1;
    uint8* const even_arena = EVEN ? my_arena : other_arena;

    const bfp16ebs8* const x_buf[2] = {
        (const bfp16ebs8*)(my_arena + OFF_X0),
        (const bfp16ebs8*)(my_arena + OFF_X1),
    };
    bfp16ebs8* const my_w0 = (bfp16ebs8*)(my_arena + OFF_W0);
    bfp16ebs8* const my_w1 = (bfp16ebs8*)(my_arena + OFF_W1);
    const bfp16ebs8* const other_w0 = (const bfp16ebs8*)(other_arena + OFF_W0);
    const bfp16ebs8* const other_w1 = (const bfp16ebs8*)(other_arena + OFF_W1);
    bf16* const scr = (bf16*)(my_arena + OFF_SCR);
    bfp16ebs8* const h_buf[2] = {
        (bfp16ebs8*)(even_arena + OFF_H0 + (EVEN ? 0 : 288)),
        (bfp16ebs8*)(even_arena + OFF_H1 + (EVEN ? 0 : 288)),
    };
    bf16* const yacc = (bf16*)(my_arena + OFF_YACC);

    const uint8* const qw0 = even_arena + OFF_QW0;
    const uint8* const qw1 = even_arena + OFF_QW1;
    bf16* const y_buf[2] = {
        (bf16*)(even_arena + OFF_Y0),
        (bf16*)(even_arena + OFF_Y1),
    };

    int xbuf = 0;
    int hbuf = 0;
    int ybuf = 0;

    // ---- Phase 1: Gate + Up (8 groups x 8 ks=2048 -> 32 FF ch/group) + SwiGLU -> bfp16 H ----
    for (int q = 0; q < 8; q++) {
        for (int ks = 0; ks < 8; ks++) {
            qw_acquire<EVEN>(L_QW0_CONS);
            _Q4_K_bfp16_q4m(my_w0, qw0, H, scr);
            qw_release<EVEN>(L_QW0_PROD);

            qw_acquire<EVEN>(L_QW1_CONS);
            _Q4_K_bfp16_q4m(my_w1, qw1, H, scr);
            qw_release<EVEN>(L_QW1_PROD);

            pair_barrier<EVEN>();

            for (int m = 0; m < M16; m += 2) {
                _lock_acquire(L_X_CONS, 1);
                bf16* ym0 = yacc + m * 512;
                bf16* ym1 = yacc + (m + 1) * 512;
                if (ks == 0) {
                    mm_m16_pair<EVEN, true>(ym0, ym1, x_buf[xbuf], my_w0, my_w1, other_w0, other_w1);
                } else {
                    mm_m16_pair<EVEN, false>(ym0, ym1, x_buf[xbuf], my_w0, my_w1, other_w0, other_w1);
                }
                _lock_release(L_X_PROD, 1);
                xbuf ^= 1;
            }

            pair_barrier<EVEN>();
        }

        // Epilogue: SwiGLU + column unzip + pack [H_e (72 w), H_o (72 w)] into even core's H slot
        for (int m = 0; m < M16; m++) {
            glu_chunk_aie(yacc + m * 512, scr);

            if constexpr (EVEN) {
                _lock_acquire(L_H_PROD, 1);
            }
            pair_barrier<EVEN>();

            pack_h_chunk(scr, h_buf[hbuf]);

            pair_barrier<EVEN>();
            if constexpr (EVEN) {
                _lock_release(L_H_CONS, 1);
            }
            hbuf ^= 1;
        }
    }

    // ---- Phase 2: Down (16 groups x 2 ks=512 -> 64 D ch/group) -> bf16 Y ----
    for (int g = 0; g < 16; g++) {
        for (int ks = 0; ks < 2; ks++) {
            qw_acquire<EVEN>(L_QW0_CONS);
            _Q4_K_bfp16_q4m(my_w0, qw0, H, scr);
            qw_release<EVEN>(L_QW0_PROD);

            qw_acquire<EVEN>(L_QW1_CONS);
            _Q4_K_bfp16_q4m(my_w1, qw1, H, scr);
            qw_release<EVEN>(L_QW1_PROD);

            pair_barrier<EVEN>();

            for (int m = 0; m < M16; m += 2) {
                _lock_acquire(L_X_CONS, 1);
                bf16* ym0 = yacc + m * 512;
                bf16* ym1 = yacc + (m + 1) * 512;
                if (ks == 0) {
                    mm_m16_pair<EVEN, true>(ym0, ym1, x_buf[xbuf], my_w0, my_w1, other_w0, other_w1);
                } else {
                    mm_m16_pair<EVEN, false>(ym0, ym1, x_buf[xbuf], my_w0, my_w1, other_w0, other_w1);
                }
                _lock_release(L_X_PROD, 1);
                xbuf ^= 1;
            }

            pair_barrier<EVEN>();
        }

        // Epilogue: convert 8 fp32 tiles -> bf16 + unzip 4 pairs into even core's Y ping-pong buffer
        for (int m = 0; m < M16; m++) {
            if constexpr (EVEN) {
                _lock_acquire(L_Y_PROD, 2);
            }
            pair_barrier<EVEN>();

            pack_y_half(yacc + m * 512, y_buf[ybuf] + (EVEN ? 0 : 512));

            pair_barrier<EVEN>();
            if constexpr (EVEN) {
                _lock_release(L_Y_CONS, 2);
            }
            ybuf ^= 1;
        }
    }
}

template <bool EVEN>
static inline __attribute__((always_inline)) void moe_main(
    int32_t* my_arena_w,
    int32_t* other_arena_w,
    const int32_t* rtp_in) {
    uint8* const my_arena = reinterpret_cast<uint8*>(my_arena_w);
    uint8* const other_arena = reinterpret_cast<uint8*>(other_arena_w);
    const volatile int32_t* const rtp = reinterpret_cast<const volatile int32_t*>(rtp_in);

    while (true) {
        _lock_acquire(L_GO, 1);
        const int n_exp = rtp[RTP_N_EXP];
        const int M16 = rtp[RTP_M16];
        if (n_exp > 0 && M16 > 0) {
            const auto prev_rnd = aie::swap_rounding(aie::rounding_mode::conv_even);
            for (int e = 0; e < n_exp; e++) {
                run_expert<EVEN>(my_arena, other_arena, M16);
            }
            aie::set_rounding(prev_rnd);
        }
    }
}

}  // namespace q4m_moe
