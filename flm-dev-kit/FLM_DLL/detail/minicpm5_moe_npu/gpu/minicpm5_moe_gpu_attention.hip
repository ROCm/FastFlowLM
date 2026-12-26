// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

// The attention of minicpm5:15b-a2.5b's prefill on a Radeon GPU, for the heads the NPU does not compute
// (minicpm5_moe_gpu_attention.hpp). bf16 in and out; scores, softmax and sums in fp32, products in fp16.
// Compiled into ../minicpm5_moe_gpu_attention_code.hpp by build_kernel.py; run that after a change here.
#include <hip/hip_runtime.h>
#include <cstdint>

constexpr int Q_PER_KV = 16;  // q heads that share one of the model's KV heads
constexpr int T = 64;         // a workgroup holds 64 q rows and walks the keys 64 at a time
typedef _Float16 hfx2 __attribute__((ext_vector_type(2)));
union U { uint32_t u; hfx2 h; };

__device__ __forceinline__ float dot_hf(uint32_t a, uint32_t b, float c) { U x, y; x.u = a; y.u = b; return __builtin_amdgcn_fdot2(x.h, y.h, c, false); }
__device__ __forceinline__ _Float16 lo(uint32_t p) { return (_Float16)__uint_as_float(p << 16); }
__device__ __forceinline__ _Float16 hi(uint32_t p) { return (_Float16)__uint_as_float(p & 0xffff0000u); }
__device__ __forceinline__ uint32_t pack(_Float16 a, _Float16 b) { U x; x.h = hfx2{a, b}; return x.u; }
__device__ __forceinline__ uint4 hf4(uint4 v) { return make_uint4(pack(lo(v.x), hi(v.x)), pack(lo(v.y), hi(v.y)), pack(lo(v.z), hi(v.z)), pack(lo(v.w), hi(v.w))); }  // bf16 pairs to fp16 pairs: exact from 2^-17 to 65504, below that the last bits go
__device__ __forceinline__ uint32_t to_bf(float f) { uint32_t u = __float_as_uint(f); return (u + 0x7fffu + ((u >> 16) & 1u)) >> 16; }

/// \brief attention of workgroups wg0 .. wg0 + grid - 1, each 64 q rows of one head, over all their keys
/// \param Q [heads][L][DH] of heads first_head .., L a multiple of 64; read once, so it may be host memory
/// \param K, V [KV heads][cap][DH], from the KV head of first_head on; rows up to the next multiple of 64
///        past pos0 + L are read, and those past a q row's own position are masked
/// \param O like Q; written once
extern "C" __global__ void minicpm5_moe_attention(const uint4* Q, const uint4* K, const uint4* V, uint4* O,
                                                  int first_head, int wg0, int L, int pos0, int cap) {
  // [pair][row group]: neighbouring threads read neighbouring addresses, so no LDS bank conflicts
  __shared__ uint4 Ql[64][16], Kl[64][16], Vl[32][32], Pl[32][16];
  __shared__ float4 Ml[16][16];
  const int g = wg0 + blockIdx.x, blocks = L / T, head = g / blocks, qb = g % blocks;
  const int kvh = (first_head + head) / Q_PER_KV - first_head / Q_PER_KV;
  const int t = threadIdx.x, hi4 = t >> 4, lo4 = t & 15;
  const uint4* q0 = Q + ((size_t)head * L + qb * T) * 16;
  const uint4* k0 = K + (size_t)kvh * cap * 16; const uint4* v0 = V + (size_t)kvh * cap * 16;
  {
    uint4 r[4]; for (int b = 0; b < 4; ++b) { r[b] = q0[(4 * lo4 + b) * 16 + hi4]; r[b] = hf4(r[b]); }
    Ql[4 * hi4 + 0][lo4] = make_uint4(r[0].x, r[1].x, r[2].x, r[3].x); Ql[4 * hi4 + 1][lo4] = make_uint4(r[0].y, r[1].y, r[2].y, r[3].y);
    Ql[4 * hi4 + 2][lo4] = make_uint4(r[0].z, r[1].z, r[2].z, r[3].z); Ql[4 * hi4 + 3][lo4] = make_uint4(r[0].w, r[1].w, r[2].w, r[3].w);
  }
  float M[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY}, sum[4] = {}, out[4][8] = {};
  const int tiles = (pos0 + qb * T + T - 1) / T + 1;  // up to the last q row's own key; pos0 may be any position
  for (int kt = 0; kt < tiles; ++kt) {
    {
      uint4 r[4]; const uint4* p = k0 + ((size_t)kt * T + 4 * lo4) * 16 + hi4;
      for (int b = 0; b < 4; ++b) { r[b] = p[b * 16]; r[b] = hf4(r[b]); }
      Kl[4 * hi4 + 0][lo4] = make_uint4(r[0].x, r[1].x, r[2].x, r[3].x); Kl[4 * hi4 + 1][lo4] = make_uint4(r[0].y, r[1].y, r[2].y, r[3].y);
      Kl[4 * hi4 + 2][lo4] = make_uint4(r[0].z, r[1].z, r[2].z, r[3].z); Kl[4 * hi4 + 3][lo4] = make_uint4(r[0].w, r[1].w, r[2].w, r[3].w);
      const int kk = t >> 3, db = t & 7; const uint4* pv = v0 + ((size_t)kt * T + 2 * kk) * 16 + 2 * db;
      for (int c = 0; c < 2; ++c) {
        uint4 a = pv[c], b = pv[16 + c];
        Vl[kk][4 * db + 2 * c] = make_uint4(pack(lo(a.x), lo(b.x)), pack(hi(a.x), hi(b.x)), pack(lo(a.y), lo(b.y)), pack(hi(a.y), hi(b.y)));
        Vl[kk][4 * db + 2 * c + 1] = make_uint4(pack(lo(a.z), lo(b.z)), pack(hi(a.z), hi(b.z)), pack(lo(a.w), lo(b.w)), pack(hi(a.w), hi(b.w)));
      }
    }
    __syncthreads();
    float S[4][4] = {};
    for (int j = 0; j < 64; ++j) {
      const uint4 q = Ql[j][hi4], k = Kl[j][lo4]; const uint32_t qa[4] = {q.x, q.y, q.z, q.w}, kb[4] = {k.x, k.y, k.z, k.w};
#pragma unroll
      for (int a = 0; a < 4; ++a)
#pragma unroll
        for (int b = 0; b < 4; ++b) S[a][b] = dot_hf(qa[a], kb[b], S[a][b]);
    }
    float m[4];
#pragma unroll
    for (int a = 0; a < 4; ++a) {
      const int row = pos0 + qb * T + 4 * hi4 + a; m[a] = -INFINITY;
#pragma unroll
      for (int b = 0; b < 4; ++b) { S[a][b] = kt * T + 4 * lo4 + b > row ? -INFINITY : S[a][b] * 0.08838834764831845f; m[a] = fmaxf(m[a], S[a][b]); }
    }
    Ml[hi4][lo4] = make_float4(m[0], m[1], m[2], m[3]);
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 16; ++i) { float4 v = Ml[hi4][i]; m[0] = fmaxf(m[0], v.x); m[1] = fmaxf(m[1], v.y); m[2] = fmaxf(m[2], v.z); m[3] = fmaxf(m[3], v.w); }
    uint32_t p0[4], p1[4]; float f[4];
#pragma unroll
    for (int a = 0; a < 4; ++a) {
      const float mn = fmaxf(M[a], m[a]); f[a] = __expf(M[a] - mn); M[a] = mn;
      float e[4]; float s = 0;
#pragma unroll
      for (int b = 0; b < 4; ++b) { e[b] = __expf(S[a][b] - mn); s += e[b]; }
      sum[a] = sum[a] * f[a] + s;
      p0[a] = pack((_Float16)e[0], (_Float16)e[1]); p1[a] = pack((_Float16)e[2], (_Float16)e[3]);
    }
    Pl[2 * lo4][hi4] = make_uint4(p0[0], p0[1], p0[2], p0[3]); Pl[2 * lo4 + 1][hi4] = make_uint4(p1[0], p1[1], p1[2], p1[3]);
    __syncthreads();
#pragma unroll
    for (int a = 0; a < 4; ++a)
#pragma unroll
      for (int e = 0; e < 8; ++e) out[a][e] *= f[a];
    for (int kk = 0; kk < 32; ++kk) {
      const uint4 p = Pl[kk][hi4], x = Vl[kk][2 * lo4], y = Vl[kk][2 * lo4 + 1];
      const uint32_t pa[4] = {p.x, p.y, p.z, p.w}, ve[8] = {x.x, x.y, x.z, x.w, y.x, y.y, y.z, y.w};
#pragma unroll
      for (int a = 0; a < 4; ++a)
#pragma unroll
        for (int e = 0; e < 8; ++e) out[a][e] = dot_hf(pa[a], ve[e], out[a][e]);
    }
    __syncthreads();
  }
  Ml[hi4][lo4] = make_float4(sum[0], sum[1], sum[2], sum[3]);
  __syncthreads();
  float s[4] = {};
#pragma unroll
  for (int i = 0; i < 16; ++i) { float4 v = Ml[hi4][i]; s[0] += v.x; s[1] += v.y; s[2] += v.z; s[3] += v.w; }
  uint4* o = O + ((size_t)head * L + qb * T) * 16;
#pragma unroll
  for (int a = 0; a < 4; ++a) {
    const float r = 1.0f / s[a]; uint32_t w[4];
#pragma unroll
    for (int e = 0; e < 4; ++e) w[e] = to_bf(out[a][2 * e] * r) | to_bf(out[a][2 * e + 1] * r) << 16;
    o[(4 * hi4 + a) * 16 + lo4] = make_uint4(w[0], w[1], w[2], w[3]);
  }
}
