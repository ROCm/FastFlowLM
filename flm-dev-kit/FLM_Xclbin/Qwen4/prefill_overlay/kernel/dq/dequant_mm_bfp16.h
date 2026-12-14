// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#pragma once
#include "aie_kernel_utils.h"
#include "q4_core.h"
#include "lut_based_ops.h"
#include "common.hpp"

constexpr int x_prod_lock = 0;
constexpr int x_cons_lock = 1;
// one producer / consumer pair per weight buffer (in the even tile; the odd core reaches them as its down locks)
constexpr int qw_prod_lock0 = 2;
constexpr int qw_cons_lock0 = 3;
constexpr int y_prod_lock = 4;
constexpr int y_cons_lock = 5;
constexpr int sync_lock = 6;
constexpr int qw_prod_lock1 = 7;
constexpr int qw_cons_lock1 = 8;

// weight format of a dispatch (RTP K_div_k[3])
constexpr int DQ_FMT_Q4K = 0;   // 32 row Q4_K units: slice 0 = unit 2 k, slice 1 = unit 2 k + 1 (GLU: gate, up)
constexpr int DQ_FMT_Q8 = 1;    // 16 row Q8_0 units, 4 per k slice: n 0-15, 16-31 (slice 0), 32-47, 48-63 (slice 1)



// y_acc layout: [m16 group][m8 row (2)][n8 tile (8)][64]; n slice s owns n8 tiles 4s..4s+3.
// A w slice buffer is two "n pairs" of 4608 B: region[pair][kt (32)][2 n blocks] of 72 B tiles.
// X chunk layout (DMA re-tiled): [k8 (16)][row (16)][k % 8], i.e. x + 128 k holds the A0 (rows 0-7)
// and A1 (rows 8-15) 8x8 tiles of k block k.
static constexpr int W_TILE_BYTES = 72;
static constexpr int W_REGION_BYTES = 32 * 2 * W_TILE_BYTES; // one n pair, all 32 k blocks of a 256 k slice

static constexpr int XC_BYTES = 16 * 2 * W_TILE_BYTES; // one x chunk (16 rows x 128 k) as bfp16 A tiles
static constexpr int XC2_BYTES = 2 * XC_BYTES;         // both chunks of a 256 k slice
static constexpr int XB_BYTES = XC_BYTES;              // dqx: one DMA buffer of the x ring
static constexpr int XB_RING = 3;

// bf16 x chunk -> bfp16 A tiles, [k8][A0, A1], converted once and then used by all four 2x2 blocks
static inline __attribute__((always_inline)) void
convert_x_chunk(const bf16 *__restrict px, uint8 *__restrict xc) {
    aie::block_vector_output_buffer_stream<bfp16ebs8, 64> xo((bfp16ebs8 *)xc);
    AIE_PREPARE_FOR_PIPELINING
    AIE_LOOP_RANGE(16, 16)
    for (int k = 0; k < 16; k++) {
        auto a0 = ::to_v64bfp16ebs8(aie::accum<accfloat, 64>(aie::load_v<64>(px)));
        auto a1 = ::to_v64bfp16ebs8(aie::accum<accfloat, 64>(aie::load_v<64>(px + 64)));
        px += 128;
        xo << a0;
        xo << a1;
    }
}

// 2 m8 x 2 n8 blocks over all 32 k blocks of the 256 k slice (both x chunks converted), both operands
// bfp16: one accumulator load/store per 128 MMULs instead of per 64
template <bool FIRST>
static inline __attribute__((always_inline)) void
mm_aie_bfp16(float *__restrict y_group, const uint8 *__restrict xc, const uint8 *__restrict w_slice0, const uint8 *__restrict w_slice1) {
    for (int s = 0; s < 2; s++) {
        const uint8 *w_slice = s == 0 ? w_slice0 : w_slice1;
        for (int pair = 0; pair < 2; pair++) {
            float *y0 = y_group + (4 * s + 2 * pair) * 64;     // m8 row 0
            float *y1 = y0 + 8 * 64;                           // m8 row 1
            // FIRST: the first k slice of a call starts from zero instead of a zeroed y_acc (no 32 KB zeroing pass)
            aie::accum<accfloat, 64> c00, c01, c10, c11;
            if constexpr (FIRST) {
                c00 = aie::zeros<accfloat, 64>(); c01 = aie::zeros<accfloat, 64>();
                c10 = aie::zeros<accfloat, 64>(); c11 = aie::zeros<accfloat, 64>();
            } else {
                c00 = aie::accum<accfloat, 64>(aie::load_v<64>(y0)); c01 = aie::accum<accfloat, 64>(aie::load_v<64>(y0 + 64));
                c10 = aie::accum<accfloat, 64>(aie::load_v<64>(y1)); c11 = aie::accum<accfloat, 64>(aie::load_v<64>(y1 + 64));
            }
            aie::block_vector_input_buffer_stream<bfp16ebs8, 64> xs((const bfp16ebs8 *)xc);
            aie::block_vector_input_buffer_stream<bfp16ebs8, 64> ws((const bfp16ebs8 *)(w_slice + pair * W_REGION_BYTES));
            AIE_PREPARE_FOR_PIPELINING
            AIE_LOOP_RANGE(16, 16)
            for (int k = 0; k < 16; k++) {
#pragma clang loop unroll(full)
                for (int u = 0; u < 2; u++) {
                    auto a0 = xs.pop();
                    auto a1 = xs.pop();
                    auto b0 = ws.pop();
                    auto b1 = ws.pop();
                    c00 = mac_8x8_8x8T(a0, b0, c00);
                    c01 = mac_8x8_8x8T(a0, b1, c01);
                    c10 = mac_8x8_8x8T(a1, b0, c10);
                    c11 = mac_8x8_8x8T(a1, b1, c11);
                }
            }
            aie::store_v(y0, c00.template to_vector<float>());
            aie::store_v(y0 + 64, c01.template to_vector<float>());
            aie::store_v(y1, c10.template to_vector<float>());
            aie::store_v(y1 + 64, c11.template to_vector<float>());
        }
    }
}

// mm_aie_bfp16 with the two x chunks wherever they are (the dqx op's x ring): the same MMULs in the same order
template <bool FIRST>
static inline __attribute__((always_inline)) void
mm_aie_bfp16_x2(float *__restrict y_group, const uint8 *__restrict xc0, const uint8 *__restrict xc1,
                const uint8 *__restrict w_slice0, const uint8 *__restrict w_slice1) {
    for (int s = 0; s < 2; s++) {
        const uint8 *w_slice = s == 0 ? w_slice0 : w_slice1;
        for (int pair = 0; pair < 2; pair++) {
            float *y0 = y_group + (4 * s + 2 * pair) * 64;
            float *y1 = y0 + 8 * 64;
            aie::accum<accfloat, 64> c00, c01, c10, c11;
            if constexpr (FIRST) {
                c00 = aie::zeros<accfloat, 64>(); c01 = aie::zeros<accfloat, 64>();
                c10 = aie::zeros<accfloat, 64>(); c11 = aie::zeros<accfloat, 64>();
            } else {
                c00 = aie::accum<accfloat, 64>(aie::load_v<64>(y0)); c01 = aie::accum<accfloat, 64>(aie::load_v<64>(y0 + 64));
                c10 = aie::accum<accfloat, 64>(aie::load_v<64>(y1)); c11 = aie::accum<accfloat, 64>(aie::load_v<64>(y1 + 64));
            }
            aie::block_vector_input_buffer_stream<bfp16ebs8, 64> ws((const bfp16ebs8 *)(w_slice + pair * W_REGION_BYTES));
            for (int v = 0; v < 2; v++) {
                aie::block_vector_input_buffer_stream<bfp16ebs8, 64> xs((const bfp16ebs8 *)(v == 0 ? xc0 : xc1));
                AIE_PREPARE_FOR_PIPELINING
                AIE_LOOP_RANGE(8, 8)
                for (int k = 0; k < 8; k++) {
#pragma clang loop unroll(full)
                    for (int u = 0; u < 2; u++) {
                        auto a0 = xs.pop();
                        auto a1 = xs.pop();
                        auto b0 = ws.pop();
                        auto b1 = ws.pop();
                        c00 = mac_8x8_8x8T(a0, b0, c00);
                        c01 = mac_8x8_8x8T(a0, b1, c01);
                        c10 = mac_8x8_8x8T(a1, b0, c10);
                        c11 = mac_8x8_8x8T(a1, b1, c11);
                    }
                }
            }
            aie::store_v(y0, c00.template to_vector<float>());
            aie::store_v(y0 + 64, c01.template to_vector<float>());
            aie::store_v(y1, c10.template to_vector<float>());
            aie::store_v(y1 + 64, c11.template to_vector<float>());
        }
    }
}

void silu_aie(bf16 *__restrict x, bf16 *__restrict o, int D){

    bf16 *x_it = x;

    constexpr int vector_size = 64;

    aie::vector<bf16, vector_size> x_vec;
    aie::vector<bf16, vector_size> o_vec;

    const int F = D / vector_size;

    for (int i = 0; i < F; i++){
        x_vec = aie::load_v<vector_size>(x_it);
        o_vec = getSiluBf16_nonLUT<vector_size>(x_vec);
        aie::store_v(o, o_vec);
        x_it += vector_size;
        o += vector_size;
    }
}

void gelu_aie(bf16 *__restrict x, bf16 *__restrict o, int D){

    bf16 *x_it = x;

    constexpr int vector_size = 64;

    aie::vector<bf16, vector_size> x_vec;
    aie::vector<bf16, vector_size> o_vec;

    const int F = D / vector_size;

    for (int i = 0; i < F; i++){
        x_vec = aie::load_v<vector_size>(x_it);
        o_vec = getGeluBf16_nonLUT<vector_size>(x_vec);
        aie::store_v(o, o_vec);
        x_it += vector_size;
        o += vector_size;
    }
}

// GLU epilogue (rtp_activate == 3): the two n slices of a core hold the gate channels (slice 0, n8 tiles 0-3) and
// the matching up channels (slice 1, n8 tiles 4-7) of the same 32 hidden channels, so one m8 row group of
// y_acc ([8 n8 tiles][64]) yields one 256-element output chunk: silu(gate) * up on 4 tiles.
// sigmoid(g) = (g < 0 ? e : 1) / (1 + e), e = 2^(-|g| log2(e)) <= 1, so no 1 + tanh(g / 2) cancellation for g < 0
// (the vector unit's tanh is also ~2 % off). 1 / (1 + e) by two Newton steps from 16/17 - 8/17 e (|error| <= 1/17
// on [1, 2]), each r += r (1 - r (1 + e)) with the correction in fp32 accumulators: only r's own bf16 rounding is
// left. The caller rounds to nearest even (see dequant_mm_e.cc).
static inline __attribute__((always_inline)) void
glu_chunk_aie(const float *__restrict acc, bf16 *__restrict out) {
    constexpr int V = 64;
    using vbf = aie::vector<bf16, V>;
    using vacc = aie::accum<accfloat, V>;
    const vbf zero = aie::zeros<bf16, V>();
    const vbf one = aie::broadcast<bf16, V>(1.0f);
    // log2(e) = hi + lo, both bf16, for an fp32-exact exponent; -|g| log2(e) = g (-/+ log2(e)) (no bf16 negate
    // in the backend)
    const vbf log2e_hi_p = aie::broadcast<bf16, V>(1.4453125f), log2e_hi_n = aie::broadcast<bf16, V>(-1.4453125f);
    const vbf log2e_lo_p = aie::broadcast<bf16, V>(-0.00261746f), log2e_lo_n = aie::broadcast<bf16, V>(0.00261746f);
    const vbf r0_slope = aie::broadcast<bf16, V>(-8.0f / 17.0f);
    vacc r0_base, ones;
    r0_base.from_vector(aie::broadcast<float, V>(16.0f / 17.0f));
    ones.from_vector(aie::broadcast<float, V>(1.0f));
    for (int t = 0; t < 4; t++) {
        vacc au, ag;
        ag.from_vector(aie::load_v<V>(acc + t * V));
        au.from_vector(aie::load_v<V>(acc + (t + 4) * V));
        const vbf up = au.template to_vector<bf16>();
        const vbf gate = ag.template to_vector<bf16>();
        const auto neg = aie::lt(gate, zero);
        const vbf c_hi = aie::select(log2e_hi_n, log2e_hi_p, neg);
        const vbf c_lo = aie::select(log2e_lo_n, log2e_lo_p, neg);
        const vacc x = aie::mac(aie::mul(gate, c_hi), gate, c_lo);
        const vbf e = aie::exp2<bf16>(x.template to_vector<float>());
        vbf r = aie::mac(r0_base, e, r0_slope).template to_vector<bf16>();
        for (int it = 0; it < 2; it++) {
            // d = 1 - r - e r, then r + r d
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

template <typename T_in, typename T_out>
void passThrough_aie(const T_in *restrict in, T_out *restrict out) {
    const int vec_factor = 64;
    for (int c = 0; c < y_slice; c += vec_factor) {
        aie::accum<accfloat, vec_factor> c_acc_in;
        c_acc_in.from_vector(aie::load_v<vec_factor>(in + c));
        aie::store_v(out + c, c_acc_in.template to_vector<T_out>());
    }
}

// the weight locks live in the even tile: its own for the even core, the down neighbour's for the odd one
template <bool EVEN>
static inline __attribute__((always_inline)) void qw_acquire(int lock_id) {
    if constexpr (EVEN) _lock_acquire(lock_id, 1); else _down_lock_acquire(lock_id, 1);
}
template <bool EVEN>
static inline __attribute__((always_inline)) void qw_release(int lock_id) {
    if constexpr (EVEN) _lock_release(lock_id, 1); else _down_lock_release(lock_id, 1);
}
// rendezvous of the pair: credit the other core's sync lock, take one from our own
template <bool EVEN>
static inline __attribute__((always_inline)) void pair_sync() {
    if constexpr (EVEN) _up_lock_release(sync_lock, 1); else _down_lock_release(sync_lock, 1);
    _lock_acquire(sync_lock, 1);
}

// One call: an m x 64 tile of y over all of K. Both cores of a row pair dequantise their half of BOTH n slices of
// each 256 k slice into bfp16 tiles (slice 0 in the even tile, slice 1 in the odd tile; the even core writes n pair
// 0 of each, the odd core n pair 1), rendezvous, then each multiplies its own x rows against the 64 n of both
// slices: every x chunk is streamed once per k slice, not once per n slice.
// Weight buffers qw0 / qw1 (even tile) each carry 2 consumer credits, one per core.
//   Q4_K: qw0 = slice 0's 32 row unit, qw1 = slice 1's; the core of half H dequantises rows 16 H .. 16 H + 15.
//   Q8_0: two rounds per k slice, round s = slice s: qw0 = rows 0-15 (the even core), qw1 = rows 16-31 (the odd).
//
// XB (the dqx op): x arrives already as bfp16 A tiles (host/xbfp.hpp), one 2304 B chunk per DMA buffer in a ring
// of XB_RING at x_ping; an m16 group holds both its chunks while it multiplies, the third buffer fills meanwhile.
// A call's chunk count is no multiple of 3, so the ring position lives on in *ring (reset at a switch).
// XB is a run-time flag (one out-of-line body for both ops: the core's program memory also holds sx).
template <bool EVEN>
static __attribute__((noinline)) void dequant_mm_body(bf16 *y_ping, bf16 *y_pong, bf16 *x_ping, bf16 *x_pong,
                                   uint8 *qw0, uint8 *qw1, uint8 *w_s0, uint8 *w_s1, uint8 *xc,
                                   float *y_acc, int *K_div_k, int *rtp_activate, int *ring, bool XB) {
    // Rows per core row (K_div_k[1], in 16 row groups) and the weight format (K_div_k[3]) are read once the first
    // weights of the call have arrived. Every conversion of this call rounds to nearest even (the design's default
    // mode, floor, biases each of them downwards); the mode is put back before the call returns.
    const aie::rounding_mode kernel_rnd = aie::swap_rounding(aie::rounding_mode::conv_even);
    constexpr int region = EVEN ? 0 : W_REGION_BYTES;
    constexpr int H = EVEN ? 0 : 1;
    alignas(64) bf16 scr[512];
    int m_div_m_slice = NPU_M_TILE / m_slice;
    // ping/pong parity: every call toggles each flag an even number of times, so it is `false` at every call start
    bool is_x_ping = false, is_y_ping = false;
    constexpr int k_div_k_slice = NPU_K_TILE / k_slice;
    int fmt = -1;

    int k = 0;
    do {
        for (int j = 0; j < k_div_k_slice; j++){
            qw_acquire<EVEN>(qw_cons_lock0);
            if (fmt < 0) fmt = ((volatile int *)K_div_k)[3];
            if (fmt == DQ_FMT_Q8) {
                qw_acquire<EVEN>(qw_cons_lock1);
                _Q8_bfp16((bfp16ebs8 *)(w_s0 + region), EVEN ? qw0 : qw1);
                qw_release<EVEN>(qw_prod_lock0);
                qw_release<EVEN>(qw_prod_lock1);
                qw_acquire<EVEN>(qw_cons_lock0);
                qw_acquire<EVEN>(qw_cons_lock1);
                _Q8_bfp16((bfp16ebs8 *)(w_s1 + region), EVEN ? qw0 : qw1);
                qw_release<EVEN>(qw_prod_lock0);
                qw_release<EVEN>(qw_prod_lock1);
            } else {
                _Q4_K_bfp16_q4m((bfp16ebs8 *)(w_s0 + region), qw0, H, scr);
                qw_release<EVEN>(qw_prod_lock0);
                qw_acquire<EVEN>(qw_cons_lock1);
                _Q4_K_bfp16_q4m((bfp16ebs8 *)(w_s1 + region), qw1, H, scr);
                qw_release<EVEN>(qw_prod_lock1);
            }

            // Barrier A: both halves of both w slices are written.
            pair_sync<EVEN>();

            {
                int mr = ((volatile int *)K_div_k)[1];
                m_div_m_slice = ((unsigned)(mr - 1) < (unsigned)(NPU_M_TILE / m_slice)) ? mr : NPU_M_TILE / m_slice;
            }
            if (XB) {
                int xi = *ring;
                for (int i = 0; i < m_div_m_slice; i++){
                    _lock_acquire(x_cons_lock, 2);
                    const uint8 *x0 = (const uint8 *)x_ping + xi * XB_BYTES;
                    xi = xi == XB_RING - 1 ? 0 : xi + 1;
                    const uint8 *x1 = (const uint8 *)x_ping + xi * XB_BYTES;
                    xi = xi == XB_RING - 1 ? 0 : xi + 1;
                    if (k == 0 && j == 0) mm_aie_bfp16_x2<true>(y_acc + i * m_slice * NPU_N_TILE, x0, x1, w_s0, w_s1);
                    else mm_aie_bfp16_x2<false>(y_acc + i * m_slice * NPU_N_TILE, x0, x1, w_s0, w_s1);
                    _lock_release(x_prod_lock, 2);
                }
                *ring = xi;
            } else
            for (int i = 0; i < m_div_m_slice; i++){
                // the two 128 k chunks of this m16 group arrive back to back; each DMA buffer is
                // released as soon as it is converted, so the next chunk streams in during the multiply
                for (int v = 0; v < 2; v++){
                    _lock_acquire(x_cons_lock);
                    is_x_ping = !is_x_ping;
                    const bf16 *x = is_x_ping ? x_ping : x_pong;
                    convert_x_chunk(x, xc + v * XC_BYTES);
                    _lock_release(x_prod_lock);
                }
                if (k == 0 && j == 0) mm_aie_bfp16<true>(y_acc + i * m_slice * NPU_N_TILE, xc, w_s0, w_s1);
                else mm_aie_bfp16<false>(y_acc + i * m_slice * NPU_N_TILE, xc, w_s0, w_s1);
            }
            // Barrier B: neither core reads the w slices any more.
            pair_sync<EVEN>();
        }
        k += 1;
    } while (k < K_div_k[0]);
    const int use_activation = rtp_activate[0];
    if (use_activation == 3){
        // one chunk per m8 row group: [gate | up] n8 tiles in, 4 fused n8 tiles out
        const int glu_rt = m_div_m_slice * 2;
        for (int i = 0; i < glu_rt; i++){
            _lock_acquire(y_prod_lock);
            is_y_ping = !is_y_ping;
            bf16 *y = is_y_ping ? y_ping : y_pong;
            glu_chunk_aie(y_acc + i * (8 * 64), y);
            // GLU is per channel: gate and up carry the same column order, so the output is put back afterwards
            if (Q4_Y_UNZIP && fmt != DQ_FMT_Q8) { q4_unzip_pair(y); q4_unzip_pair(y + 128); }
            _lock_release(y_cons_lock);
        }
        aie::set_rounding(kernel_rnd);
        return;
    }
    const int y_num_rt = m_div_m_slice * (m_slice * NPU_N_TILE / y_slice);
    for (int i = 0; i < y_num_rt; i++){
        _lock_acquire(y_prod_lock);
        is_y_ping = !is_y_ping;
        bf16 *y = is_y_ping ? y_ping : y_pong;
        passThrough_aie<float, bf16>(y_acc + i * y_slice, y);
        // a y chunk is 4 n8 tiles = 2 core tile pairs (Q4_K: see _Q4_K_bfp16_q4m)
        if (Q4_Y_UNZIP && fmt != DQ_FMT_Q8) { q4_unzip_pair(y); q4_unzip_pair(y + 128); }
        if (use_activation == 1){
            silu_aie(y, y, y_slice);
        }
        else if (use_activation == 2){
            gelu_aie(y, y, y_slice);
        }
        _lock_release(y_cons_lock);
    }
    aie::set_rounding(kernel_rnd);
}

