// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

// The attention of minicpm5:15b-a2.5b's prefill on a Radeon GPU, for the heads the NPU does not compute
// (minicpm5_moe_gpu_attention.hpp). bf16 in and out; scores, softmax and sums in fp32. The scores multiply the
// bf16 values as they are, P V is a product of fp16: P as bf16 costs accuracy when V has outliers.
// Compiled into ../minicpm5_moe_gpu_attention_code.hpp by build_kernel.py; run that after a change here.
//
// The structure (q in registers, K and V of a step shared by the workgroup, transposed scores, V transposed in
// LDS, softmax in log2 units) is that of gqa_flash_prefill_v6x_body in hip-ep's gqa_kernel.hip,
// Copyright (C) 2026 Advanced Micro Devices, Inc., MIT License.
#include <hip/hip_runtime.h>
#include <cstdint>

constexpr int Q_PER_KV = 16;  // q heads that share one of the model's KV heads
constexpr int HEADS = 4, ROWS = 32, KEYS = 32;  // of a workgroup: q heads, q rows of each, keys of one step
constexpr int THREADS = 256;  // 8 waves, each 16 rows of one head; also the 16-element pieces of a step's K, and of its V
constexpr int KS = 128 + 8, VS = KEYS + 8;  // row strides in LDS; the 8 keep neighbouring threads on different banks
typedef __bf16 bf_t __attribute__((ext_vector_type(16)));
typedef _Float16 hf_t __attribute__((ext_vector_type(16)));
typedef _Float16 hfx2 __attribute__((ext_vector_type(2)));
typedef float acc_t __attribute__((ext_vector_type(8)));
typedef int x16_t __attribute__((ext_vector_type(8)));  // 16 bf16 or fp16
typedef x16_t x16_lds __attribute__((aligned(16)));

// 16 x 16 x 16 product, C[m][n] += sum over k of A[m][k] B[n][k]. Lane l has row l % 16 of A and of B, and of C
// column n = l % 16, rows m = 2 e + l / 16.
__device__ __forceinline__ acc_t mm_bf(x16_t a, x16_t b, acc_t c) { return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(__builtin_bit_cast(bf_t, a), __builtin_bit_cast(bf_t, b), c); }
__device__ __forceinline__ acc_t mm_hf(x16_t a, x16_t b, acc_t c) { return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(__builtin_bit_cast(hf_t, a), __builtin_bit_cast(hf_t, b), c); }
__device__ __forceinline__ int pack(float a, float b) { return __builtin_bit_cast(int, hfx2{(_Float16)a, (_Float16)b}); }
__device__ __forceinline__ int to_hf(int p) { return pack(__int_as_float(p << 16), __int_as_float(p & 0xffff0000)); }  // a bf16 pair: exact from 2^-14 to 65504, below that the last bits go
__device__ __forceinline__ uint32_t to_bf(float f) { uint32_t u = __float_as_uint(f); return (u + 0x7fffu + ((u >> 16) & 1u)) >> 16; }
/// \brief x of lane ^ 16. The copy in asm keeps the compiler from pairing it with another move, which can make
///        the GPU read a stale x (LLVM #220348)
__device__ __forceinline__ int other_half(int x) {
  int y; asm("v_mov_b32 %0, %1" : "=v"(y) : "v"(x));
  return __builtin_amdgcn_permlanex16(y, x, 0x76543210u, 0xfedcba98u, false, false);
}
__device__ __forceinline__ float other_half(float x) { return __int_as_float(other_half(__float_as_int(x))); }
/// \brief use(i, load(i)) for 16 operands from LDS, each read two products ahead: left to itself the compiler
///        reads up to all of them first, which costs registers and time
template <typename F, typename G> __device__ __forceinline__ void stream(F&& load, G&& use) {
  x16_t ahead[2] = {load(0), load(1)};
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    const x16_t x = ahead[i % 2];
    if (i + 2 < 16) ahead[i % 2] = load(i + 2);
    use(i, x);
    __builtin_amdgcn_sched_barrier(0);
  }
}
/// \brief x is computed before the next barrier. Else the compiler moves the products behind it, with all their
///        operands in registers, and runs out of them
template <int N> __device__ __forceinline__ void finish(acc_t (&x)[N]) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+v"(x[i]));
}

/// \brief attention of workgroups wg0 .. wg0 + grid - 1, each ROWS q rows of HEADS heads, over all their keys
/// \param Q [L][heads][DH] of heads first_head .., L a multiple of ROWS; read once, so it may be host memory
/// \param K, V [KV heads][cap][DH], from the KV head of first_head on; rows up to the next multiple of KEYS
///        past pos0 + L are read, and those past a q row's own position are masked
/// \param O like Q; written once
extern "C" __global__ __launch_bounds__(THREADS) void minicpm5_moe_attention(
    const uint16_t* __restrict__ Q, const uint16_t* __restrict__ K, const uint16_t* __restrict__ V, uint16_t* __restrict__ O,
    int first_head, int wg0, int L, int pos0, int cap, int heads) {
  __shared__ uint4 Kb[KEYS * KS / 8], Vb[128 * VS / 8];
  uint16_t *Kl = (uint16_t*)Kb, *Vl = (uint16_t*)Vb;  // [key][DH], [DH][key]
  // One KV head after the other, and in it all its q heads before the next rows: workgroups that run side by side
  // read the same K and V. A group of heads starts at a multiple of HEADS and may begin before first_head.
  const int blocks = L / ROWS;
  int g = wg0 + blockIdx.x, group = first_head / HEADS, n;
  for (;; g -= n * blocks, group += n) {
    n = Q_PER_KV / HEADS - group % (Q_PER_KV / HEADS);
    if (g < n * blocks) break;
  }
  const int t = threadIdx.x, wave = __builtin_amdgcn_readfirstlane(t / 32), half = t / 16 % 2;
  const int block = __builtin_amdgcn_readfirstlane(g / n), head = __builtin_amdgcn_readfirstlane((group + g % n) * HEADS) + wave % HEADS;
  const int row0 = block * ROWS + wave / HEADS * 16, row = row0 + t % 16;
  const bool wanted = head >= first_head;
  const size_t at = ((size_t)row * heads + (wanted ? head - first_head : 0)) * 128;
  const size_t kv = (size_t)(head / Q_PER_KV - first_head / Q_PER_KV) * cap * 128;

  // A thread's piece of K: 16 dimensions of key t / 8. Of V: dimensions 16 (t / 32) .. of key t % 32, which go to
  // 16 rows of Vl. P has a half's own 8 of 16 keys first (below), so row d of Vl has the keys of d's parity first.
  const uint16_t *k0 = K + kv + t * 16, *v0 = V + kv + t % 32 * 128 + t / 32 * 16;
  const int slot = t / 32 * 16 * VS + (t & 16) + t % 16 / 2, even = slot + t % 2 * 8, odd = slot + (1 - t % 2) * 8;
  auto load = [](const uint16_t* p, int step) { return *(const x16_t*)(p + (size_t)step * (KEYS * 128)); };
  auto store_k = [&](x16_t x) { *(x16_lds*)(Kl + t / 8 * KS + t % 8 * 16) = x; };
  auto store_v = [&](x16_t x) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int p = to_hf(x[i]);
      Vl[even + 2 * i * VS] = (uint16_t)p; Vl[odd + (2 * i + 1) * VS] = (uint16_t)(p >> 16);
    }
  };

  x16_t q[8];
#pragma unroll
  for (int d = 0; d < 8; ++d) q[d] = *(const x16_t*)(Q + at + d * 16);
  acc_t out[8] = {};  // transposed: a lane has one q row and 64 of the dimensions
  float M = -INFINITY, sum = 0;
  const int steps = (pos0 + block * ROWS + ROWS - 1) / KEYS + 1;  // up to the last q row's own key; pos0 may be any position
  // the next K is fetched during a step's scores, the next V during the rest of it
  x16_t next = load(k0, 0);
  store_k(next); store_v(load(v0, 0));
  __syncthreads();
  if (1 < steps) next = load(k0, 1);
  for (int s = 0; s < steps; ++s) {
    acc_t S[2] = {};  // transposed too: 16 of the keys
    stream([&](int i) { return *(const x16_lds*)(Kl + (i % 2 * 16 + t % 16) * KS + i / 2 * 16); },
           [&](int i, x16_t k) { S[i % 2] = mm_bf(k, q[i / 2], S[i % 2]); });
    finish(S);
    __syncthreads();
    if (s + 1 < steps) { store_k(next); next = load(v0, s + 1); }

    if (s * KEYS + KEYS - 1 > pos0 + row0) {
#pragma unroll
      for (int i = 0; i < 16; ++i) if (s * KEYS + i / 8 * 16 + i % 8 * 2 + half > pos0 + row) S[i / 8][i % 8] = -INFINITY;
    }
    constexpr float SCALE = 0.08838834764831845f * 1.4426950408889634f;  // log2(e) / sqrt(DH)
    float m = -INFINITY;
#pragma unroll
    for (int i = 0; i < 16; ++i) m = fmaxf(m, S[i / 8][i % 8]);
    m = fmaxf(M, fmaxf(m, other_half(m)) * SCALE);
    const float f = __builtin_amdgcn_exp2f(M - m);
    M = m;
    x16_t P[2]; float ps = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float a = __builtin_amdgcn_exp2f(fmaf(S[i / 4][i % 4 * 2], SCALE, -m)), b = __builtin_amdgcn_exp2f(fmaf(S[i / 4][i % 4 * 2 + 1], SCALE, -m));
      ps += a; ps += b;
      P[i / 4][i % 4] = pack(a, b); P[i / 4][i % 4 + 4] = other_half(P[i / 4][i % 4]);
    }
    sum = sum * f + ps + other_half(ps);
    if (__builtin_amdgcn_ballot_w32(f != 1.0f)) {  // seldom, once the first keys are done
#pragma unroll
      for (int d = 0; d < 8; ++d) out[d] *= f;
    }
    stream([&](int i) { return *(const x16_lds*)(Vl + (i % 8 * 16 + t % 16) * VS + i / 8 * 16); },
           [&](int i, x16_t v) { out[i % 8] = mm_hf(v, P[i / 8], out[i % 8]); });
    finish(out);
    __syncthreads();
    if (s + 1 < steps) { store_v(next); if (s + 2 < steps) next = load(k0, s + 2); }
  }
  if (!wanted) return;
  // a half has every other dimension: they trade, so that each writes 8 neighbours
  const float r = 1.0f / sum;
#pragma unroll
  for (int d = 0; d < 8; ++d) {
    int w[4];
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const int a = to_bf(out[d][e] * r), b = to_bf(out[d][e + 4] * r), c = other_half(half ? a : b);
      w[e] = half ? c | b << 16 : a | c << 16;
    }
    *(int4*)(O + at + d * 16 + half * 8) = make_int4(w[0], w[1], w[2], w[3]);
  }
}
