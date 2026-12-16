// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

// sx: Q8_0 x bfp16 matmul for the dense prefill products, one core = 8 mg m x 128 n per call, y_acc in bf16
// between k slices (the acc16 structure on Q8_0 units).
//
// A row pair (even core below, odd core above) shares the 128 weight rows of its column: 8 Q8_0 units (16 rows x
// 256 k each, 4736 B) per 256 k slice. Units 0, 2, 4, 6 arrive in the even tile (qw_e), 1, 3, 5, 7 in the odd tile
// (qw_o), one unit at a time. In round i each core dequantises its k half (even: k 0-127, odd: k 128-255) of units
// 2 i and 2 i + 1 into half region i of its own w ([kt 16][n8 4] transposed bfp16 tiles: n8 0-1 = unit 2 i, n8 2-3 =
// unit 2 i + 1), and both cores then multiply their own x rows by all 128 n: kt 0-15 come from the even tile, kt 16-31
// from the odd tile. Column n of the core's y = 16 u + row of unit u.
//
// x arrives already in bfp16: one chunk = one m8 row group x 256 k = [kt 32] A tiles of 72 B.
// y_acc: bf16 [slot 16][n8 16][64], lanes [r 8][n 8]; m8 group g of a call lives in slot ((ring + g / 4) % 4) 4 + g % 4,
// so that the 4-chunk output DMA ring carries on across calls of any mg (a multiple of 4).
// Included inside namespace dq (its lock helpers, _splat8, AIE_LOOP_RANGE).
#pragma once

namespace sx {

constexpr int x_prod_lock = 0;
constexpr int x_cons_lock = 1;
constexpr int qw_prod_lock = 2;
constexpr int qw_cons_lock = 3;
constexpr int y_prod_lock = 4;
constexpr int y_cons_lock = 5;
constexpr int sync_lock = 6;

static constexpr int TILE_BYTES = 72;                     // one bfp16 8x8 tile
static constexpr int HALF_REGION = 16 * 4 * TILE_BYTES;   // [kt 16][n8 4] = 4608 B
static constexpr int Y_ROW_GROUP = 16 * 64;               // one m8 group of y_acc: 16 n8 tiles (elements)
static constexpr int Y_CHUNK = 4 * Y_ROW_GROUP;           // one output DMA chunk: 4 m8 groups (elements)

static inline __attribute__((always_inline)) aie::accum<accfloat, 64> acc_ld(const bf16 *p) {
    return aie::accum<accfloat, 64>(aie::load_v<64>(p));
}
static inline __attribute__((always_inline)) void acc_st(bf16 *p, const aie::accum<accfloat, 64> &c) {
    aie::store_v(p, c.template to_vector<bf16>());
}

// one m8 x chunk ([kt 32] A tiles) against the 4 half region pairs of the k slice (as acc16's mac14u: out of line,
// one body for both cores, the first k slice clears y8 in memory)
static __attribute__((noinline)) void
mac14u(bf16 *__restrict y8, const uint8 *__restrict x0, const uint8 *__restrict x1, const uint8 *const *__restrict wh) {
    AIE_LOOP_RANGE(4, 4)
    for (int b = 0; b < 4; b++) {
        bf16 *y = y8 + b * 4 * 64;
        aie::accum<accfloat, 64> c0 = acc_ld(y), c1 = acc_ld(y + 64), c2 = acc_ld(y + 128), c3 = acc_ld(y + 192);
        {
            aie::block_vector_input_buffer_stream<bfp16ebs8, 64> xs((const bfp16ebs8 *)x0);
            aie::block_vector_input_buffer_stream<bfp16ebs8, 64> ws((const bfp16ebs8 *)wh[2 * b]);
#pragma clang loop unroll(full)
            for (int k = 0; k < 16; k++) {
                auto a = xs.pop();
                auto b0 = ws.pop(); auto b1 = ws.pop(); auto b2 = ws.pop(); auto b3 = ws.pop();
                c0 = mac_8x8_8x8T(a, b0, c0); c1 = mac_8x8_8x8T(a, b1, c1);
                c2 = mac_8x8_8x8T(a, b2, c2); c3 = mac_8x8_8x8T(a, b3, c3);
            }
        }
        {
            aie::block_vector_input_buffer_stream<bfp16ebs8, 64> xs((const bfp16ebs8 *)x1);
            aie::block_vector_input_buffer_stream<bfp16ebs8, 64> ws((const bfp16ebs8 *)wh[2 * b + 1]);
#pragma clang loop unroll(full)
            for (int k = 0; k < 16; k++) {
                auto a = xs.pop();
                auto b0 = ws.pop(); auto b1 = ws.pop(); auto b2 = ws.pop(); auto b3 = ws.pop();
                c0 = mac_8x8_8x8T(a, b0, c0); c1 = mac_8x8_8x8T(a, b1, c1);
                c2 = mac_8x8_8x8T(a, b2, c2); c3 = mac_8x8_8x8T(a, b3, c3);
            }
        }
        acc_st(y, c0); acc_st(y + 64, c1); acc_st(y + 128, c2); acc_st(y + 192, c3);
    }
}

// k half kh of two Q8_0 units (d bf16 [g 8][row 16] at 0, q int8 [hp 2][kt 32][r 8][k 8] at 256, row 8 hp + r)
// -> one half region: per kt the tiles a rows 0-7, a rows 8-15, b rows 0-7, b rows 8-15. w = d q, exact in fp32,
// rounded once to bfp16 (as _Q8_bfp16).
static __attribute__((noinline)) void
dq_pair(uint8 *__restrict out, const uint8 *__restrict qa, const uint8 *__restrict qb, int kh) {
    const bf16 *da = (const bf16 *)qa, *db = (const bf16 *)qb;
    const int8 *pa = (const int8 *)(qa + 256), *pb = (const int8 *)(qb + 256);
    aie::block_vector_output_buffer_stream<bfp16ebs8, 64> wo((bfp16ebs8 *)out);
    for (int g4 = 0; g4 < 4; g4++) {
        const int g = 4 * kh + g4;
        const aie::vector<bf16, 64> sal = _splat8(aie::load_v<8>(da + 16 * g)), sah = _splat8(aie::load_v<8>(da + 16 * g + 8));
        const aie::vector<bf16, 64> sbl = _splat8(aie::load_v<8>(db + 16 * g)), sbh = _splat8(aie::load_v<8>(db + 16 * g + 8));
        AIE_PREPARE_FOR_PIPELINING
        AIE_LOOP_RANGE(4, 4)
        for (int kt = 4 * g; kt < 4 * g + 4; kt++) {
            aie::accum<accfloat, 64> al, ah, bl, bh;
            al.from_vector(aie::to_float(aie::load_v<64>(pa + 64 * kt), 0));
            ah.from_vector(aie::to_float(aie::load_v<64>(pa + 2048 + 64 * kt), 0));
            bl.from_vector(aie::to_float(aie::load_v<64>(pb + 64 * kt), 0));
            bh.from_vector(aie::to_float(aie::load_v<64>(pb + 2048 + 64 * kt), 0));
            wo << ::to_v64bfp16ebs8(aie::mul(al.template to_vector<bf16>(), sal));
            wo << ::to_v64bfp16ebs8(aie::mul(ah.template to_vector<bf16>(), sah));
            wo << ::to_v64bfp16ebs8(aie::mul(bl.template to_vector<bf16>(), sbl));
            wo << ::to_v64bfp16ebs8(aie::mul(bh.template to_vector<bf16>(), sbh));
        }
    }
}

// rendezvous of the two cores of the row pair (sync lock 6 of both tiles)
template <bool EVEN>
static inline __attribute__((always_inline)) void pair_barrier() {
    if constexpr (EVEN) _up_lock_release(sync_lock, 1);
    else _down_lock_release(sync_lock, 1);
    _lock_acquire(sync_lock, 1);
}

// qw buffer of unit parity p (0: even tile, 1: odd tile), seen from this core
template <bool EVEN, int P>
static inline __attribute__((always_inline)) void qw_acquire() {
    if constexpr (EVEN == (P == 0)) _lock_acquire(qw_cons_lock, 1);
    else if constexpr (EVEN) _up_lock_acquire(qw_cons_lock, 1);
    else _down_lock_acquire(qw_cons_lock, 1);
}
template <bool EVEN, int P>
static inline __attribute__((always_inline)) void qw_release() {
    if constexpr (EVEN == (P == 0)) _lock_release(qw_prod_lock, 1);
    else if constexpr (EVEN) _up_lock_release(qw_prod_lock, 1);
    else _down_lock_release(qw_prod_lock, 1);
}

static inline __attribute__((always_inline)) void zero_group(bf16 *__restrict y) {
    const aie::vector<bf16, 64> z = aie::zeros<bf16, 64>();
    for (int i = 0; i < Y_ROW_GROUP; i += 64) aie::store_v(y + i, z);
}

// silu over one output chunk, two vectors per iteration
static __attribute__((noinline)) void silu_chunk(bf16 *__restrict y) {
    constexpr int V = 64;
    for (int i = 0; i < Y_CHUNK; i += 2 * V) {
        aie::vector<bf16, V> a = aie::load_v<V>(y + i), b = aie::load_v<V>(y + i + V);
        aie::vector<bf16, V> sa = getSiluBf16_nonLUT<V>(a), sb = getSiluBf16_nonLUT<V>(b);
        aie::store_v(y + i, sa);
        aie::store_v(y + i + V, sb);
    }
}

static inline __attribute__((always_inline)) int slot(int ring, int g) { return ((ring + (g >> 2)) & 3) * 4 + (g & 3); }

// one call: k_slices x (4 dequantisation rounds, mg m8 groups); RTPs read once the first unit of the call is in
template <bool EVEN>
static inline __attribute__((always_inline)) void
sx_body(uint8 *arena, uint8 *other, int *rtp) {
    const aie::rounding_mode kernel_rnd = aie::swap_rounding(aie::rounding_mode::conv_even);
    volatile int *rtp_v = rtp;
    bf16 *y_acc = (bf16 *)(arena + CT_SX_Y_ACC);
    const uint8 *x_ping = arena + CT_SX_X0, *x_pong = arena + CT_SX_X1;
    const uint8 *qw_e = (EVEN ? arena : other) + CT_SX_QW, *qw_o = (EVEN ? other : arena) + CT_SX_QW;
    uint8 *w_mine = arena + CT_SX_W;
    const uint8 *w_first = w_mine, *w_second = other + CT_SX_W;
    constexpr int x_first = EVEN ? 0 : 16 * TILE_BYTES, x_second = 16 * TILE_BYTES - x_first;
    const uint8 *wh[8];
    for (int b = 0; b < 4; b++) { wh[2 * b] = w_first + b * HALF_REGION; wh[2 * b + 1] = w_second + b * HALF_REGION; }
    constexpr int kh = EVEN ? 0 : 1;
    bool is_x_ping = false;   // ks mg chunks per call, an even count: false at every call start

    int k_slices = 1, mg = 16, ring = 0;
    int k = 0;
    do {
        for (int i = 0; i < 4; i++) {
            qw_acquire<EVEN, 0>();
            qw_acquire<EVEN, 1>();
            if (k == 0 && i == 0) {
                k_slices = rtp_v[RTP_SX_KS];
                mg = rtp_v[RTP_SX_MG];
                ring = rtp_v[RTP_SX_RING];
            }
            dq_pair(w_mine + i * HALF_REGION, qw_e, qw_o, kh);
            qw_release<EVEN, 0>();
            qw_release<EVEN, 1>();
            // both cores have taken their credit of this round's units before either takes one of the next
            // (same buffers); after round 3: all 4 half regions of both tiles are written
            pair_barrier<EVEN>();
        }

        for (int g = 0; g < mg; g++) {
            bf16 *y8 = y_acc + slot(ring, g) * Y_ROW_GROUP;
            // the previous call's output DMA has sent this chunk of y_acc before the first slice overwrites it
            if (k == 0) {
                if ((g & 3) == 0) _lock_acquire(y_prod_lock, 1);
                zero_group(y8);
            }
            _lock_acquire(x_cons_lock, 1);
            is_x_ping = !is_x_ping;
            const uint8 *xc = is_x_ping ? x_ping : x_pong;
            pair_barrier<EVEN>();
            mac14u(y8, xc + x_first, xc + x_second, wh);
            _lock_release(x_prod_lock, 1);
        }
        // neither core reads the w half regions any more
        pair_barrier<EVEN>();
        k += 1;
    } while (k < k_slices);

    const int act = rtp_v[RTP_SX_ACT];
    for (int c = 0; c < mg / 4; c++) {
        if (act == 1) silu_chunk(y_acc + ((ring + c) & 3) * Y_CHUNK);
        _lock_release(y_cons_lock, 1);
    }
    rtp_v[RTP_SX_RING] = (ring + mg / 4) & 3;
    aie::set_rounding(kernel_rnd);
}

}  // namespace sx
