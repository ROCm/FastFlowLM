//===- mm.cc - the kernel of the images of the op mm (steps from RTP word 1) ---------------*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// y = act(x W^T + b), act chosen at run time. One call of mm_xr_call is one launch of the core: it waits for the lock
// `go`, reads the RTP word (groups << RTP_ACT_BITS | act; iron/mm_design.py), and runs `groups` y groups with the
// epilogue of `act`. The host writes the word and gives `go` for each call, so one program image has each activation.
//   act 0 (none): the asm leaf kernel/asm/mm_xr_tiles.s does the tiles of a y group in one call, x and W from the two
//     stream ports, each tile stored to an L1 y slot under the first MMACs of the next tile. The bias is step 0 of both
//     streams (x = 1, 0, ..; W = the bias in k 0): the leaf does not know it.
//   act 1 (GELU): a tile is two asm leaves: kernel/asm/mm_xr_tile_f32.s (the K loop from the two stream ports; the fp32
//     sums of the 64 x 64 tile go to L1 after the last MMAC) and kernel/asm/mm_xr_gelu.s (y = bf16(GELU(sums)), 16 cycles
//     a vector of 32). The GELU cannot hide under the MMACs of the next tile (the 8 vector registers hold the stream
//     rings), so the tile is not a part of a multi-tile leaf.
// GELU, tanh form: x s(x), s - 1/2 = x c Q(xc^2), xc = x clamped to [-GELU_CLAMP, GELU_CLAMP]; Q has degree 7 (error
// less than 3e-4 abs).
// The core calls mm_init one time: round to nearest even in each fp32 -> bf16 narrowing, the constants of GELU.
//
//===----------------------------------------------------------------------===//

#include <aie_api/aie.hpp>

#include "mm_params.hpp" // namespace mm_img: the RTP layout and the act codes are the same in all plain images

typedef bfloat16 bf16;

extern "C" void mm_xr_tiles(bf16 *y_now, bf16 *y_next, int steps, int tiles, int lock_prod, int lock_cons);
extern "C" void mm_xr_tile_f32(float *sums, int steps);
extern "C" void mm_xr_gelu(const float *sums, bf16 *y, const float *consts, float *scratch, int batches);
extern "C" void mm_xr_silu(const float *sums, bf16 *y, int batches, int is_sig);

// Peano moves a bare event0() past a call. A call to a noinline function keeps the order.
__attribute__((noinline)) static void trace_sync0() { event0(); }
__attribute__((noinline)) static void trace_sync1() { event1(); }

inline constexpr int RTP_ACT_BITS = mm_img::RTP_ACT_BITS, RTP_TILES_BITS = mm_img::RTP_TILES_BITS, ACT_NONE = mm_img::ACT_NONE,
                     ACT_GELU = mm_img::ACT_GELU, ACT_SILU = mm_img::ACT_SILU, ACT_SIGMOID = mm_img::ACT_SIGMOID; // iron/mm_design.py
inline constexpr float GELU_CLAMP = 4.0f;
inline constexpr int GELU_DEGREE = 7;
inline constexpr float GELU_Q[GELU_DEGREE + 1] = {3.988631964e-01f,  -6.645286828e-02f, 9.848847985e-03f,
                                                  -1.094154664e-03f, 8.651334792e-05f,  -4.507724043e-06f,
                                                  1.364966806e-07f,  -1.800606220e-09f};
inline constexpr int LANES = 32;                 // fp32 lanes of a GELU vector
inline constexpr int ROWS = 64, N_TILE = 64;     // a tile (the MMAC tile of the leaf)
inline constexpr int ROW_VECS = N_TILE / LANES;
inline constexpr int GELU_BATCH = 3;             // vectors of a batch of the asm epilogue
// The asm epilogue does whole batches: 129 vectors for the 128 of a tile. The sums and y buffers of the design
// have room for the one more vector (iron/mm_design.py: y_ty, sums_ty).
inline constexpr int GELU_BATCHES = (ROWS * ROW_VECS + GELU_BATCH - 1) / GELU_BATCH;
inline constexpr int GELU_CONSTS = GELU_DEGREE + 4; // lo, hi, q7 .. q0, half

#ifndef MM_XR_GELU_C
#define MM_XR_GELU_C 0
#endif

alignas(128) static float gelu_consts[GELU_CONSTS * LANES];
alignas(128) static float gelu_scratch[GELU_BATCH * LANES];

/// The core calls it one time: the rounding of each fp32 -> bf16 narrowing, the constant vectors of the GELU epilogue.
extern "C" void mm_init() {
  aie::set_rounding(aie::rounding_mode::conv_even);
  float c[GELU_CONSTS];
  c[0] = -GELU_CLAMP, c[1] = GELU_CLAMP, c[GELU_CONSTS - 1] = 0.5f;
  for (int k = 0; k <= GELU_DEGREE; k++)
    c[2 + k] = GELU_Q[GELU_DEGREE - k];
  for (int i = 0; i < GELU_CONSTS; i++)
    for (int j = 0; j < LANES; j++)
      gelu_consts[i * LANES + j] = c[i];
}

#if MM_XR_GELU_C
/// y = GELU(sums), one row (ROW_VECS vectors) a trip (the code of the old kernel; for an A/B run).
__attribute__((noinline)) static void epilogue_gelu(const float *restrict sums, bf16 *restrict y) {
  using vf = aie::vector<float, LANES>;
  const vf lo = aie::broadcast<float, LANES>(-GELU_CLAMP), hi = aie::broadcast<float, LANES>(GELU_CLAMP);
#pragma clang loop min_iteration_count(ROWS)
  for (int r = 0; r < ROWS; r++) {
    vf x2[ROW_VECS], p[ROW_VECS];
#pragma unroll
    for (int j = 0; j < ROW_VECS; j++) {
      const vf xc = aie::min(aie::max(aie::load_v<LANES>(sums + r * N_TILE + j * LANES), lo), hi);
      x2[j] = aie::mul(xc, xc).to_vector<float>();
      p[j] = aie::broadcast<float, LANES>(GELU_Q[GELU_DEGREE]);
    }
#pragma unroll
    for (int k = GELU_DEGREE - 1; k >= 0; k--) {
#pragma unroll
      for (int j = 0; j < ROW_VECS; j++) {
        aie::accum<accfloat, LANES> a(aie::broadcast<float, LANES>(GELU_Q[k]));
        p[j] = aie::mac(a, x2[j], p[j]).to_vector<float>();
      }
    }
    // x and its clamp again from L1 (the registers hold only x2 and p)
#pragma unroll
    for (int j = 0; j < ROW_VECS; j++) {
      const vf x = aie::load_v<LANES>(sums + r * N_TILE + j * LANES);
      const vf xc = aie::min(aie::max(x, lo), hi);
      aie::accum<accfloat, LANES> half(aie::broadcast<float, LANES>(0.5f));
      vf s = aie::mac(half, xc, p[j]).to_vector<float>();
      aie::accum<accfloat, LANES> a;
      a.from_vector(aie::mul(x, s).to_vector<float>());
      aie::store_v(y + r * N_TILE + j * LANES, a.to_vector<bf16>());
    }
  }
}
#endif

/// act != 0: `tiles` tiles of `steps` MMAC steps; `yp` tracks the active L1 y slot across odd-tile groups and reruns.
static void group_act(bf16 *y0, bf16 *y1, float *sums, int steps, int tiles, int lock_prod, int lock_cons, int &yp, int act) {
  bf16 *const y[2] = {y0, y1};
  for (int t = 0; t < tiles; t++) {
    mm_xr_tile_f32(sums, steps);
    bf16 *ys = y[(yp + t) & 1];
    acquire_greater_equal(ys, lock_prod, 1);
    if (act == ACT_GELU) {
#if MM_XR_GELU_C
      epilogue_gelu(sums, ys);
#else
      mm_xr_gelu(sums, ys, gelu_consts + GELU_CONSTS / 2 * LANES, gelu_scratch, GELU_BATCHES); // the 6th constant: the offsets are +-
#endif
    } else {
      mm_xr_silu(sums, ys, GELU_BATCHES, act == ACT_SIGMOID ? 1 : 0);
    }
    release(ys, lock_cons, 1);
  }
  yp ^= (tiles & 1);
}

/// One call. `rtp`: word 0 = groups << (RTP_ACT_BITS + RTP_TILES_BITS) | tiles << RTP_ACT_BITS | act, word 1 = `steps`.
/// `yp` persists in .bss across rerun calls to stay in step with the core's 2-BD CT_MM2S_Y ring when `tiles` is odd (g = 1).
extern "C" void mm_call(int *rtp, bf16 *y0, bf16 *y1, float *sums, int lock_prod, int lock_cons, int lock_go) {
  static int yp;
  acquire_greater_equal(rtp, lock_go, 1);
  const int word = ((volatile int *)rtp)[0], steps = ((volatile int *)rtp)[1];
  const int act = word & ((1 << RTP_ACT_BITS) - 1), tiles = (word >> RTP_ACT_BITS) & ((1 << RTP_TILES_BITS) - 1),
            groups = word >> (RTP_ACT_BITS + RTP_TILES_BITS);
  for (int g = 0; g < groups; g++) {
    trace_sync0();
    if (act != ACT_NONE) {
      group_act(y0, y1, sums, steps, tiles, lock_prod, lock_cons, yp, act);
    } else {
      mm_xr_tiles(yp ? y1 : y0, yp ? y0 : y1, steps, tiles, lock_prod, lock_cons);
      yp ^= (tiles & 1);
    }
    trace_sync1();
  }
}
