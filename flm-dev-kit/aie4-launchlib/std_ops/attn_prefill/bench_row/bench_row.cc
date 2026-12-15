// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// One-core bench of attn_prefill_row: 64 q rows against cfg[0] key blocks of 64 keys (no causal mask).
// Output: y [4 d tiles][64 rows][64] fp32 (not normalized) and l [64] fp32.
#include <aie_api/aie.hpp>
#include <stdint.h>
typedef bfloat16 bf16;
extern "C" {
void attn_mm(const bf16 *x, const void *port, int steps, int cfg0);
void attn_mm2(const bf16 *x, const void *port, int unused, int cfg0);
void attn_ld(const float *y);
void attn_hdr(int32_t *dst, const void *port, int pairs);
void attn_s(float *S);
void attn_exp(bf16 *P, const bf16 *xb, const bf16 *img, bf16 *P1, float c);
void attn_l(const bf16 *P, float *ones_l);
void attn_vt(bf16 *vt);
}
__attribute__((noinline)) static void trace_sync0() { event0(); }
__attribute__((noinline)) static void trace_sync1() { event1(); }

enum { ROWS = 64, TILES = 4, CFG_IDX_BLOCKS = 0, CFG_IDX_PASS = 1, CFG_IDX_SCALE = 2, CFG_IDX_STEPS = 3, CFG_IDX_BIAS = 4,
       CFG_IDX_MODE = 5, CFG_IDX_T0 = 6 };
static const void *const PORT = (const void *)1;  // the images come on stream port 1
enum { MASK_LANE = 3, BF16_ONE = 0x3f80, BF16_MASK = 0xc580 /* -4096 */ };

// bf16 bits of a positive integer (truncated to 8 bits)
static inline uint16_t int_to_bf16(uint32_t v) {
  if (v == 0) return 0;
  const int e = 31 - __builtin_clz(v);
  return (uint16_t)(((127 + e) << 7) | (((v << (31 - e)) >> 24) & 0x7f));
}

// integer part of an fp32 (|value| < 2^30), from its bits
static inline int32_t float_bits_to_int(uint32_t u) {
  const int e = (int)((u >> 23) & 0xff) - 127;
  if (e < 0) return 0;
  const uint32_t m = (u & 0x7fffff) | 0x800000;
  const int32_t v = e >= 23 ? (int32_t)(m << (e - 23)) : (int32_t)(m >> (23 - e));
  return (u >> 31) ? -v : v;
}

// m_ref of a row = the integer part of its largest score; x row of the bias step = [bf16(bias0 - m_ref), 0 ...]
__attribute__((noinline)) static void row_bias(const int32_t *restrict S, uint16_t *restrict xb, int bias0, int t0) {
  for (int r = 0; r < ROWS; ++r) {
    int32_t m = -(1 << 30);
    const int last = t0 + (r >> 3), nv = last < 63 ? last + 1 : 64;  // keys of block 0 that the token of this row sees
    for (int j = 0; j < nv; ++j) {
      const int32_t v = float_bits_to_int((uint32_t)S[r * 64 + j]);
      m = v > m ? v : m;
    }
    const int32_t b = bias0 - m;
    xb[r * 32] = int_to_bf16(b > 1 ? (uint32_t)b : 1u);
  }
}

// bias image lanes MASK_LANE + i (token i of the q block): -4096 for the keys after the token (key0 = first key of the block)
__attribute__((noinline)) static void mask_image(uint16_t *restrict img, int key0, int t0) {
  for (int n = 0; n < 64; ++n)
    for (int i = 0; i < 8; ++i) img[n * 32 + MASK_LANE + i] = key0 + n > t0 + i ? BF16_MASK : 0;
}

extern "C" void bench(int32_t *restrict cfg, uint16_t *restrict q, float *restrict y0, float *restrict y1, float *restrict y2,
                      float *restrict y3, uint16_t *restrict ol, uint16_t *restrict P, uint16_t *restrict img,
                      uint16_t *restrict xb) {
  const int nb = cfg[CFG_IDX_BLOCKS], n = cfg[CFG_IDX_PASS], steps = cfg[CFG_IDX_STEPS], mode = cfg[CFG_IDX_MODE];
  float c;
  __builtin_memcpy(&c, &cfg[CFG_IDX_SCALE], 4);
  float *const y[TILES] = {y0, y1, y2, y3};
  const aie::vector<float, 32> zero = aie::zeros<float, 32>();
  for (int t = 0; t < TILES; ++t)
    for (int i = 0; i < ROWS * 64; i += 32) aie::store_v(y[t] + i, zero);
  for (int i = 0; i < 256; ++i) ol[i] = i < 32 ? 0x3f80 : 0;       // ones, pad, l = 0
  for (int i = 0; i < ROWS * 32; ++i) img[i] = (i & 31) == 0 ? 0x3f80 : 0;  // lane k = 0 of each piece is 1
  for (int i = 0; i < ROWS * 32; ++i) xb[i] = (i & 31) == MASK_LANE + (i >> 8) ? BF16_ONE : 0;  // row r = 8 token + head
  const int t0 = cfg[CFG_IDX_T0];  // token i of the q block sees the keys 0 .. t0 + i
  bool masked = false;
  if (mode == 6) {  // header leaf: the first 128 B of the stream into P, 2 + 2 * 3 reads
    attn_hdr((int32_t *)P, PORT, 3);
    return;
  }
  if (mode == 4 || mode == 5) {  // transposer: x = one-hot rows [2 steps][64 rows][32]; V^T tiles [64 d][64 keys] into P
    for (int i = 0; i < 2 * ROWS * 32; ++i) q[i] = 0;
    for (int a = 0; a < ROWS; ++a) q[((a >> 5) * ROWS + a) * 32 + (a & 31)] = BF16_ONE;
    for (int t = 0; t < (mode == 4 ? 2 : TILES); ++t) {
      attn_mm2((const bf16 *)q, PORT, 0, 1);
      attn_vt((bf16 *)(P + (t & 1) * 4096));
    }
    return;
  }
  trace_sync0();
  for (int b0 = 0; b0 < nb; b0 += n) {
    for (int b = 0; b < n; ++b) {
      attn_mm((const bf16 *)q, PORT, steps, 1);
      if (b0 + b == 0) {
        attn_s((float *)P);
        if (mode == 3) return;  // P = the fp32 scores of block 0
        row_bias((const int32_t *)P, xb, cfg[CFG_IDX_BIAS], t0);
      }
      const int key0 = 64 * (b0 + b);
      const bool m = key0 + 63 > t0;
      if (m || masked) mask_image(img, key0, t0);
      masked = m;
      attn_exp((bf16 *)(P + b * 4096), (const bf16 *)xb, (const bf16 *)img, (bf16 *)(P + b * 4096 + 2048), c);
      attn_l((const bf16 *)(P + b * 4096), (float *)ol);
    }
    if (mode == 1) continue;  // QK + exp only (timing split)
    for (int t = 0; t < TILES; ++t) {
      if (b0 == 0) {
        attn_mm((const bf16 *)P, PORT, 2 * n, 1);
      } else {
        attn_ld(y[t]);
        attn_mm((const bf16 *)P, PORT, 2 * n, 0);
      }
      attn_s(y[t]);
    }
  }
  trace_sync1();
}
