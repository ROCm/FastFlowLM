// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

// Dense tiling, transposed WMMA, softmax and lane exchange adapted from MiniCPM5 WP-84 (2a13e1659),
// itself derived from hip-ep's gqa_flash_prefill_v6x_body (AMD, MIT). Q and K are BF16, P and V are
// FP16 for the WMMA product, and the softmax, accumulators, gate and output are FP32.
#include <hip/hip_runtime.h>
#include <cstdint>

namespace {
constexpr int DH = 256, NH = 16, Q_PER_KV = 8;
constexpr int HEADS = 4, ROWS = 32, KEYS = 32, THREADS = 256;
constexpr int KS = DH + 8, VS = KEYS + 8;
constexpr int SHARDS = 2, SK = 16, SVS = SK + 8;
constexpr float SCALE = 1.4426950408889634f / 16;  // log2(e) / sqrt(DH)
using bf_t = __bf16 __attribute__((ext_vector_type(16)));
using hf_t = _Float16 __attribute__((ext_vector_type(16)));
using hfx2 = _Float16 __attribute__((ext_vector_type(2)));
using acc_t = float __attribute__((ext_vector_type(8)));
using x16_t = unsigned __attribute__((ext_vector_type(8)));
using x16_lds = x16_t __attribute__((aligned(16)));

__device__ __forceinline__ acc_t mm_bf(x16_t a, x16_t b, acc_t c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(__builtin_bit_cast(bf_t, a), __builtin_bit_cast(bf_t, b), c);
}
__device__ __forceinline__ acc_t mm_hf(x16_t a, x16_t b, acc_t c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(__builtin_bit_cast(hf_t, a), __builtin_bit_cast(hf_t, b), c);
}
__device__ __forceinline__ unsigned pack(float a, float b) { return __builtin_bit_cast(unsigned, hfx2{(_Float16)a, (_Float16)b}); }
__device__ __forceinline__ unsigned to_hf(unsigned p) { return pack(__uint_as_float(p << 16), __uint_as_float(p & 0xffff0000u)); }
__device__ __forceinline__ unsigned other_half(unsigned x) {
    // Prevent the paired move that can make permlanex16 read a stale x (LLVM #220348).
    unsigned y; asm("v_mov_b32 %0, %1" : "=v"(y) : "v"(x));
    return __builtin_amdgcn_permlanex16(y, x, 0x76543210u, 0xfedcba98u, false, false);
}
__device__ __forceinline__ float other_half(float x) { return __uint_as_float(other_half(__float_as_uint(x))); }
__device__ __forceinline__ x16_t read16(const uint16_t* p) { return *(const x16_t*)p; }
__device__ __forceinline__ x16_t read_lds(const uint16_t* p) { return *(const x16_lds*)p; }

// V's leading 8 values are the keys of the dimension's parity; P uses the same order.
template <int STRIDE> __device__ __forceinline__ void store_v(uint16_t* v, int key, int dim, x16_t x) {
    const int slot = dim * STRIDE + (key & 16) + key % 16 / 2;
    const int even = slot + key % 2 * 8, odd = slot + (1 - key % 2) * 8;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const unsigned p = to_hf(x[i]);
        v[even + 2 * i * STRIDE] = (uint16_t)p;
        v[odd + (2 * i + 1) * STRIDE] = (uint16_t)(p >> 16);
    }
}

// WMMA's columns are queries, each lane holding even or odd keys of a column. Both lanes keep
// the same maximum and denominator. `out` is likewise transposed across dimensions.
template <int N> __device__ __forceinline__ void softmax(const acc_t (&s)[N], x16_t (&p)[N],
                                                           float& m, float& sum, acc_t (&out)[DH / 16]) {
    float mx = -INFINITY;
#pragma unroll
    for (int i = 0; i < 8 * N; ++i) mx = fmaxf(mx, s[i / 8][i % 8]);
    mx = fmaxf(m, fmaxf(mx, other_half(mx)) * SCALE);
    const float f = __builtin_amdgcn_exp2f(m - mx);
    m = mx;
    float ps = 0;
#pragma unroll
    for (int i = 0; i < 4 * N; ++i) {
        const float a = __builtin_amdgcn_exp2f(fmaf(s[i / 4][i % 4 * 2], SCALE, -m));
        const float b = __builtin_amdgcn_exp2f(fmaf(s[i / 4][i % 4 * 2 + 1], SCALE, -m));
        ps += a + b;
        p[i / 4][i % 4] = pack(a, b);
        p[i / 4][i % 4 + 4] = other_half(p[i / 4][i % 4]);
    }
    sum = sum * f + ps + other_half(ps);
    if (__builtin_amdgcn_ballot_w32(f != 1.0f)) {
#pragma unroll
        for (int d = 0; d < DH / 16; ++d) out[d] *= f;
    }
}

__device__ __forceinline__ float gated(float x, float g) {
    return x / (1.0f + __builtin_amdgcn_exp2f(fminf(fmaxf(-g, -80.0f), 80.0f) * 1.4426950408889634f));
}

// Force the LDS reads to finish before the tile is overwritten, without keeping their operands live.
template <int N> __device__ __forceinline__ void computed(acc_t (&x)[N]) {
#pragma unroll
    for (int i = 0; i < N; ++i) asm volatile("" : "+v"(x[i]));
}

__device__ __forceinline__ void wave_sync() {
    asm volatile("" ::: "memory");
    __builtin_amdgcn_wave_barrier();
    asm volatile("" ::: "memory");
}
}  // namespace

extern "C" __global__ __launch_bounds__(THREADS) void qwen4_moe_dense_attention(
    const uint16_t* __restrict__ Q, const float* __restrict__ G, const uint16_t* __restrict__ K,
    const uint16_t* __restrict__ V, float* __restrict__ O, const int* __restrict__ map,
    int dense_rows, int pos0, int cap, int first_head, int wg0) {
    __shared__ uint4 Kb[KEYS * KS / 8], Vb[DH * VS / 8];
    uint16_t* kl = (uint16_t*)Kb;
    uint16_t* vl = (uint16_t*)Vb;
    const int groups = (NH - first_head) / HEADS;
    const int wg = wg0 + blockIdx.x, block = wg / groups;
    const int t = threadIdx.x, wave = __builtin_amdgcn_readfirstlane(t / 32);
    const int col = t % 16, half = t / 16 % 2;
    const int head = first_head + wg % groups * HEADS + wave % HEADS;
    const int packed_row = block * ROWS + wave / HEADS * 16 + col;
    const int row = map[min(packed_row, dense_rows - 1)];
    const int at_pos = pos0 + row;
    const size_t at = ((size_t)row * (NH - first_head) + head - first_head) * DH;
    const size_t kv = (size_t)(head / Q_PER_KV - first_head / Q_PER_KV) * cap * DH;
    const int steps = (pos0 + map[min((block + 1) * ROWS, dense_rows) - 1]) / KEYS + 1;
    acc_t out[DH / 16] = {};
    float m = -INFINITY, sum = 0;
    for (int step = 0; step < steps; ++step) {
        const size_t base = kv + (size_t)step * KEYS * DH;
#pragma unroll
        for (int j = 0; j < KEYS * DH / (16 * THREADS); ++j) {
            const int i = t + j * THREADS;
            *(x16_lds*)(kl + i / (DH / 16) * KS + i % (DH / 16) * 16) = read16(K + base + i * 16);
            const int key = i % KEYS, dim = i / KEYS * 16;
            store_v<VS>(vl, key, dim, read16(V + base + key * DH + dim));
        }
        __syncthreads();
        acc_t s[2] = {};
#pragma unroll 4
        for (int d = 0; d < DH / 16; ++d) {
            const x16_t q = read16(Q + at + d * 16);
            s[0] = mm_bf(read_lds(kl + col * KS + d * 16), q, s[0]);
            s[1] = mm_bf(read_lds(kl + (col + 16) * KS + d * 16), q, s[1]);
            __builtin_amdgcn_sched_barrier(0);
        }
        if (step * KEYS + KEYS - 1 > at_pos) {
#pragma unroll
            for (int i = 0; i < KEYS / 2; ++i)
                if (step * KEYS + i / 8 * 16 + i % 8 * 2 + half > at_pos) s[i / 8][i % 8] = -INFINITY;
        }
        x16_t p[2];
        softmax(s, p, m, sum, out);
#pragma unroll
        for (int d = 0; d < DH / 16; ++d) {
            const uint16_t* v = vl + (d * 16 + col) * VS;
            out[d] = mm_hf(read_lds(v), p[0], out[d]);
            out[d] = mm_hf(read_lds(v + 16), p[1], out[d]);
            __builtin_amdgcn_sched_barrier(0);
        }
        computed(out);
        __syncthreads();
    }
    // A padded query still participates in WMMA and the lane exchanges, but cannot write a result.
    const float r = 1.0f / sum;
#pragma unroll
    for (int d = 0; d < DH / 16; ++d) {
        float w[8];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const float a = out[d][e] * r, b = out[d][e + 4] * r, c = other_half(half ? a : b);
            w[2 * e] = half ? c : a;
            w[2 * e + 1] = half ? b : c;
        }
        if (packed_row < dense_rows) {
            const size_t dst = at + d * 16 + half * 8;
#pragma unroll
            for (int e = 0; e < 8; e += 4) {
                const float4 g = *(const float4*)(G + dst + e);
                *(float4*)(O + dst + e) = make_float4(gated(w[e], g.x), gated(w[e + 1], g.y),
                                                      gated(w[e + 2], g.z), gated(w[e + 3], g.w));
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(SHARDS * 32) void qwen4_moe_sparse_attention(
    const uint16_t* __restrict__ Q, const float* __restrict__ G, const uint16_t* __restrict__ K,
    const uint16_t* __restrict__ V, float* __restrict__ O, const int* __restrict__ rows,
    const int* __restrict__ indices, int cap, int first_head, int wg0) {
    // One query and its GQA group share each gather. Two waves process disjoint tiles of the
    // selection; merge their softmax results in FP32 after rescaling to the larger maximum.
    union scratch {
        uint4 v[SHARDS][DH * SVS / 8];
        float partial[SHARDS][Q_PER_KV][DH];
    };
    __shared__ scratch lds;
    __shared__ float maxima[SHARDS][Q_PER_KV], sums[SHARDS][Q_PER_KV];
    const int kv_heads = NH / Q_PER_KV - first_head / Q_PER_KV;
    const int wg = wg0 + blockIdx.x, kvh = wg % kv_heads;
    const int row = rows[3 * (wg / kv_heads)];
    const int begin = rows[3 * (wg / kv_heads) + 1], end = rows[3 * (wg / kv_heads) + 2];
    const int head0 = max(first_head, (kvh + first_head / Q_PER_KV) * Q_PER_KV);
    const int heads = Q_PER_KV - head0 % Q_PER_KV;
    const int t = threadIdx.x, lane = t % 32, col = lane % 16, half = lane / 16;
    const int shard = __builtin_amdgcn_readfirstlane(t / 32);
    const size_t at = ((size_t)row * (NH - first_head) + head0 - first_head) * DH;
    const size_t kv = (size_t)kvh * cap * DH;
    uint16_t* vl = (uint16_t*)lds.v[shard];
    const int tiles = (end - begin + SK - 1) / SK;
    const int middle = (tiles + 1) / 2;
    acc_t out[DH / 16] = {};
    float m = -INFINITY, sum = 0;
    for (int b = shard ? middle : 0; b < (shard ? tiles : middle); ++b) {
        const int start = begin + b * SK;
        const bool valid = start + col < end;
        const size_t key = valid ? kv + (size_t)indices[start + col] * DH : 0;
        const uint16_t* q = Q + at + col % heads * DH;
#pragma unroll
        for (int j = 0; j < SK * DH / (16 * 32); ++j) {
            const int i = lane + j * 32, dim = i / SK * 16;
            store_v<SVS>(vl, col, dim, valid ? read16(V + key + dim) : x16_t{});
        }
        acc_t s[1] = {};
#pragma unroll 4
        for (int d = 0; d < DH / 16; ++d) {
            const x16_t k = valid ? read16(K + key + d * 16) : x16_t{};
            s[0] = mm_bf(k, read16(q + d * 16), s[0]);
            __builtin_amdgcn_sched_barrier(0);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i)
            if (start + i * 2 + half >= end) s[0][i] = -INFINITY;
        x16_t p[1];
        softmax(s, p, m, sum, out);
        wave_sync();
#pragma unroll
        for (int d = 0; d < DH / 16; ++d) {
            out[d] = mm_hf(read_lds(vl + (d * 16 + col) * SVS), p[0], out[d]);
            __builtin_amdgcn_sched_barrier(0);
        }
        computed(out);
        wave_sync();
    }
    __syncthreads();  // The partial results reuse V's LDS after both shards have finished reading it.
    if (col < heads) {
        if (!half) { maxima[shard][col] = m; sums[shard][col] = sum; }
#pragma unroll
        for (int d = 0; d < DH / 16; ++d)
#pragma unroll
            for (int e = 0; e < 8; ++e) lds.partial[shard][col][d * 16 + e * 2 + half] = out[d][e];
    }
    __syncthreads();
    for (int i = t; i < heads * DH; i += SHARDS * 32) {
        const int h = i / DH, d = i % DH;
        const float m0 = maxima[0][h], m1 = maxima[1][h], mx = fmaxf(m0, m1);
        const float f0 = __builtin_amdgcn_exp2f(m0 - mx), f1 = __builtin_amdgcn_exp2f(m1 - mx);
        const float sum = f0 * sums[0][h] + f1 * sums[1][h];
        const float x = (f0 * lds.partial[0][h][d] + f1 * lds.partial[1][h][d]) / sum;
        O[at + i] = gated(x, G[at + i]);
    }
}
