// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

// Cohere Transcribe 2 Nano subsampler, the convolutions around its two pointwise products, on one core's 64 of the 256
// channels and a column's segment of output rows. rbf: round to nearest even bf16; sums in fp32, as the host reference.
//
// MODE_STEM  mel [H][128] -> a = SiLU(rbf(conv3x3s2(mel) + b0)) [H1][64][256] -> rbf(dw3x3s2(a) + b) [.][32][256]
// MODE_DW    x [H][32][256] (a pointwise product's output) -> a = SiLU(x) -> rbf(dw3x3s2(a) + b) [.][16][256]
// Both convolutions pad one zero row / pixel on each side. RTP: [0] mode, [1] output rows L, [2] first output row t0,
// [3] H: valid input rows (mel frames / x rows), [4] H1: rows of the stem's output, [5] parameter blocks.
// The parameters, and in MODE_STEM the mel rows after them, arrive on the broadcast channel in blocks of BLOCK values.

#include <aie_api/aie.hpp>
#include "aie_kernel_utils.h"
#include <math.h>
#include "subsample_kernel.h"

// lock ids, as iron/subsample_tile.py
constexpr int x_prod_lock = 0;
constexpr int x_cons_lock = 1;
constexpr int b_prod_lock = 2;
constexpr int b_cons_lock = 3;
constexpr int o_prod_lock = 4;
constexpr int o_cons_lock = 5;
constexpr int rtp_sync_lock = 6;   // set by the host once this call's RTPs are written

constexpr int MODE_STEM = 0, MODE_DW = 1;
constexpr int BLOCK = 192;         // bf16 values of a broadcast block
constexpr int MEL = 128;
constexpr int MEL_ROW = 192;       // a mel ring row: zeros, the 128 bins from index 32 on, zeros
constexpr int UNIT_PX = 16;        // pixels of an output unit

extern "C" {
    void subsample(
        bf16 *__restrict o_ping,
        bf16 *__restrict o_pong,
        bf16 *__restrict x_ping,
        bf16 *__restrict x_pong,
        bf16 *__restrict bc,
        bf16 *__restrict ring,
        bf16 *__restrict params,
        bf16 *__restrict mel,
        int * rtp,
        int row
    ){
        // Peano's loader does not zero .bss: the ping / pong selectors live in .data
        AIE_PERSIST_ZERO static bool is_x_ping = false;
        AIE_PERSIST_ZERO static bool is_o_ping = false;

        aie::set_rounding(aie::rounding_mode::conv_even);

        _lock_acquire(rtp_sync_lock);
        const int mode = rtp[0];
        const int L = rtp[1], t0 = rtp[2], H = rtp[3], H1 = rtp[4], blocks = rtp[5];
        const int c0 = row * CH;

        for (int i = 0; i < blocks; i++) {
            _lock_acquire(b_cons_lock);
            copy_elems(params + i * BLOCK, bc, BLOCK);
            _lock_release(b_prod_lock);
        }
        zero_elems(ring, 3 * ROW);
        zero_elems(mel, 3 * MEL_ROW);

        auto o_take = [&]() -> bf16* {
            _lock_acquire(o_prod_lock);
            is_o_ping = !is_o_ping;
            return is_o_ping ? o_ping : o_pong;
        };
        // ring slot of input row r (r >= -1)
        auto slot = [&](int r) -> bf16* { return ring + ((r + 3) % 3) * ROW; };

        const bf16 *dw_w, *dw_b;
        int have = 2 * t0 - 2;        // last input row of the depthwise conv that is in the ring
        int have_mel = 4 * t0 - 4;    // MODE_STEM: last mel row in the mel ring
        if (mode == MODE_STEM) {
            dw_w = params + 10 * C;
            dw_b = params + 19 * C;
        } else {
            dw_w = params;
            dw_b = params + 9 * C;
        }
        const int in_px = mode == MODE_STEM ? 64 : 32, units = mode == MODE_STEM ? 2 : 1;

        for (int j = 0; j < L; j++) {
            const int ho = t0 + j;
            while (have < 2 * ho + 1) {
                const int r = ++have;
                bf16* dst = slot(r);
                if (r < 0 || r >= (mode == MODE_STEM ? H1 : H)) {
                    zero_elems(dst, ROW);
                } else if (mode == MODE_DW) {
                    _lock_acquire(x_cons_lock);
                    is_x_ping = !is_x_ping;
                    const bf16* x_in = is_x_ping ? x_ping : x_pong;
                    for (int i = 0; i < in_px * CH / VEC; i++) aie::store_v(dst + CH + i * VEC, silu(aie::load_v<VEC>(x_in + i * VEC)));
                    _lock_release(x_prod_lock);
                } else {
                    while (have_mel < 2 * r + 1) {
                        const int m = ++have_mel;
                        bf16* md = mel + ((m + 6) % 3) * MEL_ROW;
                        if (m < 0 || m >= H) {
                            zero_elems(md, MEL_ROW);
                        } else {
                            _lock_acquire(b_cons_lock);
                            for (int i = 0; i < MEL / VEC; i++) aie::store_v(md + VEC + i * VEC, aie::load_v<VEC>(bc + i * VEC));
                            md[VEC - 1] = (bf16)0.0f;   // unaligned view below: bin x is read at md[VEC - 1 + x + 1]
                            _lock_release(b_prod_lock);
                        }
                    }
                    const bf16* m3[3] = {mel + ((2 * r - 1 + 6) % 3) * MEL_ROW + VEC - 1, mel + ((2 * r + 6) % 3) * MEL_ROW + VEC - 1,
                                         mel + ((2 * r + 1 + 6) % 3) * MEL_ROW + VEC - 1};
                    stem_row(dst, m3, params, params + 9 * C, c0);
                }
            }
            const bf16* r3[3] = {slot(2 * ho - 1), slot(2 * ho), slot(2 * ho + 1)};
            for (int u = 0; u < units; u++) {
                bf16* o_out = o_take();
                dw_row(o_out, r3, u * UNIT_PX, UNIT_PX, dw_w, dw_b, c0);
                _lock_release(o_cons_lock);
            }
        }
    }
}
