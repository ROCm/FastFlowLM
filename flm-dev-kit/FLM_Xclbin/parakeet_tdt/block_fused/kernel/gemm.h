// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

// Product core of the fused Parakeet block (iron/block_fused_aie.py): all S strips of 16 rows of its core row x 64
// columns of every 512-column N block, k in chunks of 128. x and w arrive in bfp16; y leaves as bf16 or as the next
// product's bfp16 x.
#pragma once
#include "aie_kernel_utils.h"
#include "silu.h"

using MMUL = aie::mmul<8, 8, 8, bfp16ebs8, bfp16ebs8, accauto>;

// core locks, as in iron/block_fused_aie.py
constexpr int W_PROD = 0, W_CONS = 1, X_PROD = 4, X_CONS = 5, Y_PROD = 6, Y_CONS = 7;

constexpr unsigned KT = 16;          // 8-k tiles per 128 k chunk
constexpr unsigned UNR = 2, II = 8;
constexpr int MAX_STRIPS = 6;        // accumulator slots, one per y descriptor of the core
constexpr int SLOT_FLOATS = 1024;    // 16 rows x 64 columns
constexpr int RTP_SLOT_WORDS = 8;

AIE_PING_FLAG w_pong = false;    // the weight buffer the next chunk lands in (carries over between calls)
AIE_PING_FLAG x_pong = false;    // the x strip buffer the next strip lands in
AIE_PING_FLAG rtp_slot = false;  // the RTP slot of the next call: the host writes call n + 1's while call n runs
__attribute__((section(".data"))) static int y_slot = 0;   // the accumulator slot (= y descriptor) of the next strip (.data: Peano's loader does not zero .bss)

#include "glue.h"

// One 2x2 block of 8x8 tiles over the KT k tiles of a chunk; acc = 4 x 64 floats, contiguous.
// x: [KT][rows 0-7 | rows 8-15] tiles; w: [jp 4][KT][2 column tiles], w_tile0 selects jp.
template <bool FIRST>
static inline __attribute__((always_inline)) void pass2x2(float *__restrict acc, const bfp16ebs8 *__restrict px,
                                                          const bfp16ebs8 *__restrict pw, unsigned w_tile0) {
    MMUL Y00, Y01, Y10, Y11;
    if constexpr (FIRST) {
        Y00 = MMUL(aie::zeros<accfloat, 64>()); Y01 = MMUL(aie::zeros<accfloat, 64>());
        Y10 = MMUL(aie::zeros<accfloat, 64>()); Y11 = MMUL(aie::zeros<accfloat, 64>());
    } else {
        Y00 = MMUL(aie::load_v<64>(acc));
        Y01 = MMUL(aie::load_v<64>(acc + 64));
        Y10 = MMUL(aie::load_v<64>(acc + 128));
        Y11 = MMUL(aie::load_v<64>(acc + 192));
    }
    aie::block_vector_input_buffer_stream<bfp16ebs8, 64> xs(px);
    aie::block_vector_input_buffer_stream<bfp16ebs8, 64> ws(pw);
    ws.seek(w_tile0);
    AIE_PREPARE_FOR_PIPELINING
    AIE_LOOP_RANGE(KT / UNR, KT / UNR)
    AIE_TRY_INITIATION_INTERVAL(II)
    for (unsigned i = 0; i < KT / UNR; ++i) {
#pragma unroll
        for (unsigned u = 0; u < UNR; ++u) {
            auto X0 = xs.pop(); auto X1 = xs.pop();
            auto W0 = ws.pop(); auto W1 = ws.pop();
            Y00.mac(X0, aie::op_transpose(W0));
            Y01.mac(X0, aie::op_transpose(W1));
            Y10.mac(X1, aie::op_transpose(W0));
            Y11.mac(X1, aie::op_transpose(W1));
        }
    }
    aie::store_v(acc, Y00.template to_vector<float>());
    aie::store_v(acc + 64, Y01.template to_vector<float>());
    aie::store_v(acc + 128, Y10.template to_vector<float>());
    aie::store_v(acc + 192, Y11.template to_vector<float>());
}

// one 16-row strip against the 64 columns of the chunk: 4 blocks of 16 x 16, 256 floats each
template <bool FIRST>
static inline void strip_pass(float *__restrict acc, const uint8 *__restrict x, const uint8 *__restrict w) {
#if defined(GEMM_NO_MAC)   // probe build: data movement and control only
    return;
#endif
    for (unsigned jp = 0; jp < 4; jp++)
        pass2x2<FIRST>(acc + jp * 256, (const bfp16ebs8 *)x, (const bfp16ebs8 *)w, jp * 2 * KT);
}

static inline __attribute__((always_inline)) aie::vector<bfloat16, 64> to_bf16(const aie::vector<float, 64> &v) {
    aie::accum<accfloat, 64> a;
    a.from_vector(v);
    return a.to_vector<bfloat16>();
}

// act 0: fp32 slot -> bf16, in place as four row-major 16 x 16 blocks at 512 B steps (block p of the slot's floats
// starts at 1024 p, so every block overwrites only blocks already done); the y descriptor sends 16 rows of 64.
static inline void epilogue_bf16(float *acc) {
    bfloat16 *out = (bfloat16 *)acc;
    for (int p = 0; p < 4; p++) {
        const float *src = acc + 256 * p;
        const aie::vector<bfloat16, 64> v00 = to_bf16(aie::load_v<64>(src));
        const aie::vector<bfloat16, 64> v01 = to_bf16(aie::load_v<64>(src + 64));
        const aie::vector<bfloat16, 64> v10 = to_bf16(aie::load_v<64>(src + 128));
        const aie::vector<bfloat16, 64> v11 = to_bf16(aie::load_v<64>(src + 192));
        const auto [z0, z1] = aie::interleave_zip(v00, v01, 8);
        const auto [z2, z3] = aie::interleave_zip(v10, v11, 8);
        bfloat16 *o = out + 256 * p;
        aie::store_v(o, z0);
        aie::store_v(o + 64, z1);
        aie::store_v(o + 128, z2);
        aie::store_v(o + 192, z3);
    }
}

// act 2: fp32 slot -> bf16 (RNE) -> bfp16: this core's half of the next product's x strip, [8 k tiles][2 row halves]
// [8 rows][9 B] = 1152 B, built in `scratch`, then copied in 32 B pieces to where the y descriptor's re-tiling (output
// word o <- slot word 8 (o / 32) + 128 ((o / 8) % 4) + o % 8) sends them first and in order. The memtile keeps the
// first 288 words of the 512 that leave. The rounding matches the host's encode_block_hw of the bf16 value.
// With SILU, y = rbf(h * sigmoid(h)) of the bf16 product h first (the FFN up products).
template <bool SILU>
static inline void epilogue_bfp16(float *acc, uint8 *scratch) {
    if constexpr (SILU) silu::silu_inplace(acc);
    auto act = [](const float *src) { return aie::accum<accfloat, 64>(to_bf16(aie::load_v<64>(src))); };
    aie::block_vector_output_buffer_stream<bfp16ebs8, 64> xo((bfp16ebs8 *)scratch);
    for (int p = 0; p < 4; p++) {
        const float *src = acc + 256 * p;
        const aie::accum<accfloat, 64> a00 = act(src);
        const aie::accum<accfloat, 64> a01 = act(src + 64);
        const aie::accum<accfloat, 64> a10 = act(src + 128);
        const aie::accum<accfloat, 64> a11 = act(src + 192);
        // k tile 2p: rows 0-7 (Y00), rows 8-15 (Y10); k tile 2p + 1: Y01, Y11
        xo << a00.template to_vector<bfp16ebs8>();
        xo << a10.template to_vector<bfp16ebs8>();
        xo << a01.template to_vector<bfp16ebs8>();
        xo << a11.template to_vector<bfp16ebs8>();
    }
    const int32 *src = (const int32 *)scratch;
    int32 *dst = (int32 *)acc;
    for (int o = 0; o < 288; o += 8) {
        const aie::vector<int32, 8> v = aie::load_v<8>(src + o);
        aie::store_v(dst + 8 * (o / 32) + 128 * ((o / 8) % 4), v);
    }
}

#if defined(GEMM_PROF)
// profile build: cycle sums over a run, written over the first 8 words of the last y strip of every call
// [0] call, [1] W wait, [2] X wait, [3] Y_PROD wait, [4] strip passes, [5] epilogues, [6] passes, [7] calls
__attribute__((section(".data"))) static uint32_t prof[8] = {0, 0, 0, 0, 0, 0, 0, 0};
static inline __attribute__((always_inline)) uint32_t now() { return (uint32_t)read_tm(0x340F8); }
#define PROF_T(v) const uint32_t v = now()
#define PROF_ADD(i, t0) prof[i] += now() - (t0)
#else
#define PROF_T(v)
#define PROF_ADD(i, t0)
#endif

#if defined(GEMM_PROBE)
// probe build: after the last strip of a call the core repeats n strip passes on data it holds (times the core alone)
static inline void probe_work(int n, float *acc, const uint8 *x, const uint8 *w) {
    for (int i = 0; i < n; i++) strip_pass<false>(acc, x, w);
}
#endif

// RTP, two slots of 8 words (call n of a run reads slot n % 2; word 16 marks call 0): [0] k chunks of 128 (KC),
// [1] N blocks of 512, [2] act (0: bf16 y, 2: bfp16 y as the next product's x, 3: as 2 after SiLU), [3] strips (1 ... MAX_STRIPS),
// [5] / [6] probe builds only.
static inline void gemm_body(float *acc, uint8 *x0, uint8 *x1, uint8 *w0, uint8 *w1, uint8 *scratch, int *rtp_base, float *f1, float *f2) {
    const aie::rounding_mode old_rnd = aie::swap_rounding(aie::rounding_mode::conv_even);
    bool wb = w_pong;
    bool xb = x_pong;
    int ys = y_slot;
    // The host writes a call's RTP slot before it starts that call's transfers; a core waits for its first x strip.
    _lock_acquire(X_CONS);
    volatile int *first = (volatile int *)rtp_base + 2 * RTP_SLOT_WORDS;
    bool slot = rtp_slot;
    if (*first) {
        slot = false;
        *first = 0;
#if defined(GEMM_PROF)
        for (int i = 0; i < 8; i++) prof[i] = 0;
#endif
    }
    volatile int *rtp = (volatile int *)rtp_base + (slot ? RTP_SLOT_WORDS : 0);
    const int kc_n = rtp[0];
    const int nb = rtp[1];
    const int act = rtp[2];
    const int strips = rtp[3];
    if (act >= glue::MODE_LN) {
        // glue call: the x unit taken above was only the start signal
        _lock_release(X_PROD);
        x_pong = !xb;
        const glue::io_t io{acc, x0, x1, w0, w1, scratch, f1, f2, ((volatile int *)rtp_base)[2 * RTP_SLOT_WORDS + 1]};
        const int p4 = rtp[4], p5 = rtp[5];
        if (act == glue::MODE_LN) glue::ln_pass(io, strips, p4, p5, rtp[7]);
        else if (act == glue::MODE_CONV) glue::conv_pass(io, strips, p4);
        rtp_slot = !slot;
        aie::set_rounding(old_rnd);
        return;
    }
#if defined(GEMM_PROBE)
    const int probe_n = rtp[6];
#endif
    bool have_x = true;   // X_CONS of the first strip is already taken
#if defined(GEMM_PROF)
    PROF_T(t_call);
    prof[7]++;
#endif
    for (int j = 0; j < nb; j++) {
        for (int kc = 0; kc < kc_n; kc++) {
            PROF_T(t_w);
            _lock_acquire(W_CONS);
            PROF_ADD(1, t_w);
            const uint8 *w = wb ? w1 : w0;
            int s_slot = ys;
            for (int s = 0; s < strips; s++) {
                float *a = acc + SLOT_FLOATS * s_slot;
                s_slot = s_slot + 1 == MAX_STRIPS ? 0 : s_slot + 1;
                PROF_T(t_x);
                if (!have_x) _lock_acquire(X_CONS);
                PROF_ADD(2, t_x);
                have_x = false;
                const uint8 *x = xb ? x1 : x0;
                xb = !xb;
                if (kc == 0) {
                    PROF_T(t_y);
                    _lock_acquire(Y_PROD);
                    PROF_ADD(3, t_y);
                    PROF_T(t_p);
                    strip_pass<true>(a, x, w);
                    PROF_ADD(4, t_p);
                } else {
                    PROF_T(t_p);
                    strip_pass<false>(a, x, w);
                    PROF_ADD(4, t_p);
                }
#if defined(GEMM_PROF)
                prof[6]++;
#endif
#if defined(GEMM_PROBE)
                if (kc == kc_n - 1 && s == 0 && j == nb - 1) probe_work(probe_n, a, x, w);
#endif
                _lock_release(X_PROD);
                if (kc == kc_n - 1) {
                    PROF_T(t_e);
                    if (act == 2) epilogue_bfp16<false>(a, scratch);
                    else if (act == 3) epilogue_bfp16<true>(a, scratch);
                    else epilogue_bf16(a);
                    PROF_ADD(5, t_e);
#if defined(GEMM_PROF)
                    if (j == nb - 1 && s == strips - 1) {
                        prof[0] += now() - t_call;
                        for (int i = 0; i < 8; i++) ((uint32_t *)a)[i] = prof[i];
                        prof[0] -= now() - t_call;
                    }
#endif
                    _lock_release(Y_CONS);
                }
            }
            _lock_release(W_PROD);
            wb = !wb;
        }
        ys = (ys + strips) % MAX_STRIPS;
    }
#if defined(GEMM_PROF)
    prof[0] += now() - t_call;
#endif
    w_pong = wb;
    x_pong = xb;
    y_slot = ys;
    rtp_slot = !slot;
    aie::set_rounding(old_rnd);
}
