// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
//===----------------------------------------------------------------------===//
// mm_v.cc -- core kernel of mm_vp and mm_vt (W-broadcast vision/large-L matmul).
//===----------------------------------------------------------------------===//
#include <aie_api/aie.hpp>
#include "mm_vp_params.hpp"

typedef bfloat16 bf16;

extern "C" void mm_xr_tiles(bf16 *y_now, bf16 *y_next, int steps, int tiles, int lock_prod, int lock_cons);
extern "C" void mm_xr_tile_f32(float *sums, int steps);
extern "C" void mm_xr_gelu(const float *sums, bf16 *y, const float *q5_vec, float *scratch, int batches);

inline constexpr int LANES = 32;
inline constexpr int ROWS = 64, N_TILE = 64;
inline constexpr int GELU_BATCH = 4;
inline constexpr int GELU_BATCHES = (ROWS * (N_TILE / LANES)) / GELU_BATCH; // 32 exact
inline constexpr float GELU_Q5 = -6.7189269684e-07f;

alignas(128) static float gelu_q5[LANES];

extern "C" void vmm_init() {
  aie::set_rounding(aie::rounding_mode::conv_even);
  aie::store_v(gelu_q5, aie::broadcast<float, LANES>(GELU_Q5));
}

extern "C" void vmm_call(int *rtp, bf16 *y0, bf16 *y1, float *sums, int lock_prod, int lock_cons, int lock_go) {
  static int slot;
  acquire_greater_equal(rtp, lock_go, 1);
  const volatile int *words = (volatile int *)rtp;
  const int act = words[mm_vp::RTP_IDX_ACT], steps = words[mm_vp::RTP_IDX_STEPS], wave_tiles = words[mm_vp::RTP_IDX_TILES];
  const int full_waves = words[mm_vp::RTP_IDX_WAVES], rest_tiles = words[mm_vp::RTP_IDX_REST];
  bf16 *const y[2] = {y0, y1};
  const int waves = full_waves + (rest_tiles ? 1 : 0);
  for (int wave = 0; wave < waves; ++wave) {
    int tiles = wave < full_waves ? wave_tiles : rest_tiles;
    if (act == mm_vp::ACT_GELU) {
      for (; tiles > 0; --tiles) {
        mm_xr_tile_f32(sums, steps);
        bf16 *y_slot = y[slot];
        acquire_greater_equal(y_slot, lock_prod, 1);
        mm_xr_gelu(sums, y_slot, gelu_q5, nullptr, GELU_BATCHES);
        release(y_slot, lock_cons, 1);
        slot ^= 1;
      }
      continue;
    }
    mm_xr_tiles(y[slot], y[slot ^ 1], steps, tiles, lock_prod, lock_cons);
    slot ^= (tiles & 1);
  }
}
