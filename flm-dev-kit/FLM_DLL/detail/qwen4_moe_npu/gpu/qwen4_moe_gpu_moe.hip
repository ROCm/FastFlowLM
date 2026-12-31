// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// IQ* block layouts and codebook tables follow ggml (MIT License, https://github.com/ggml-org/llama.cpp).
// Grouped-route sudot4 tiling adapted from FLM's Qwen4 adaptive backend (kernel_source.hpp).
// Portions of this file consist of AI-generated content.

#include <hip/hip_runtime.h>
#include <cstdint>
#include "../qwen4_moe_iq_tables.hpp"

#define GROUP __launch_bounds__(256)

namespace {

using u8 = unsigned char;
using u16 = unsigned short;
using u32 = unsigned int;
using u64 = unsigned long long;

// Mirror ggml codebooks into RDNA3 constant cache (total ~33.9 KiB < 64 KiB).
__constant__ u8  c_ksigns[128]     = {
      0, 129, 130,   3, 132,   5,   6, 135, 136,   9,  10, 139,  12, 141, 142,  15,
    144,  17,  18, 147,  20, 149, 150,  23,  24, 153, 154,  27, 156,  29,  30, 159,
    160,  33,  34, 163,  36, 165, 166,  39,  40, 169, 170,  43, 172,  45,  46, 175,
     48, 177, 178,  51, 180,  53,  54, 183, 184,  57,  58, 187,  60, 189, 190,  63,
    192,  65,  66, 195,  68, 197, 198,  71,  72, 201, 202,  75, 204,  77,  78, 207,
     80, 209, 210,  83, 212,  85,  86, 215, 216,  89,  90, 219,  92, 221, 222,  95,
     96, 225, 226,  99, 228, 101, 102, 231, 232, 105, 106, 235, 108, 237, 238, 111,
    240, 113, 114, 243, 116, 245, 246, 119, 120, 249, 250, 123, 252, 125, 126, 255,
};

constexpr int G = 8;  // routes per workgroup sharing decoded weights
constexpr int E = 2;  // output columns per wave step sharing loaded activations
constexpr int kSwigluGroups  = 4;  // 512 / 4 = 128 cols/WG
constexpr int kProjectGroups = 8;  // 2048 / 8 = 256 cols/WG

struct Entry {
    int slot;    // compact slot index in staged weight buffer
    int first;   // first offset in members[] for this expert
    int count;   // total routed tokens for this expert
    int chunks;  // ceil(count / G)
    int index;   // chunk index in [0, chunks)
};

template <class T>
__device__ __forceinline__ T load_u(const u8* p) {
    T v;
    __builtin_memcpy(&v, p, sizeof(T));
    return v;
}

__device__ __forceinline__ float half_at(const u8* p) {
    return static_cast<float>(load_u<_Float16>(p));
}

__device__ __forceinline__ float half_from_u16(u16 bits) {
    _Float16 h;
    __builtin_memcpy(&h, &bits, sizeof(h));
    return static_cast<float>(h);
}

// Magnitudes in IQ2/IQ3 are strictly positive (< 128), so two's complement negation cannot carry across bytes.
__device__ __forceinline__ int with_signs(u32 magnitudes, u32 bits) {
    const u32 mask = (((bits & 15u) * 0x00204081u) & 0x01010101u) * 0xffu;
    return static_cast<int>((magnitudes ^ mask) + (mask & 0x01010101u));
}

// Exact SWAR conversion of 4 bytes gp1 in {0,1,2} -> 8*((gp1-1) +/- 1/8) in {-9,-7,-1,+1,+7,+9} with zero carry.
__device__ __forceinline__ int iq1_word(u32 gp1_word, bool delta_neg) {
    const u32 bias = delta_neg ? 0x77777777u : 0x79797979u;
    return static_cast<int>(((gp1_word << 3) + bias) ^ 0x80808080u);
}

__device__ __forceinline__ int dot4(int a, int b, int sum) {
    return __builtin_amdgcn_sudot4(true, a, true, b, sum, false);
}

__device__ __forceinline__ float sigmoid_f(float x) {
    return 1.0f / (1.0f + expf(-x));
}

template <int N, int First = 1>
__device__ __forceinline__ int owner(int lane) {
    int index = 0;
    for (int n = 1, o = First; n < N; n *= 2, o *= 2) index = index * 2 + (lane & o ? 1 : 0);
    return index;
}

template <int Lanes, int N, int First = 1>
__device__ __forceinline__ float scatter(float* v, int lane) {
    int o = First;
#pragma unroll
    for (int n = N / 2; n; n /= 2, o *= 2) {
        const bool upper = lane & o;
#pragma unroll
        for (int i = 0; i < n; ++i) {
            const float low = v[i], high = v[i + n];
            v[i] = (upper ? high : low) + __shfl_xor(upper ? low : high, o, 32);
        }
    }
    float sum = v[0];
    for (; o < Lanes; o *= 2) sum += __shfl_xor(sum, o, 32);
    return sum;
}

// ============================================================================
// Device codebook pointers (loaded once from host constant tables into global RO memory)
// ============================================================================
struct IqTables {
    const u64* iq2xxs;
    const u64* iq2xs;
    const u64* iq2s;
    const u32* iq3xxs;
    const u32* iq3s;
    const u64* iq1s;
};

// ============================================================================
// All 7 ggml IQ* block decoders: decode 32-weight group g in [0, 7] -> 8 int32 words + 2 half-scales
// ============================================================================
struct Iq1S {
    static constexpr int bytes = 50;
    static constexpr bool halves = false;
    __device__ __forceinline__ static void decode(const u8* b, int g, const IqTables& tb, int (&w)[8], float (&s)[2]) {
        const u16 qhv = load_u<u16>(b + 34 + 2 * g);
        const bool neg = (qhv & 0x8000u) != 0;
        const u32 qs4 = load_u<u32>(b + 2 + 4 * g);
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const u32 idx = ((qs4 >> (8 * l)) & 255u) | (((qhv >> (3 * l)) & 7u) << 8);
            const u64 gp1 = tb.iq1s[idx];
            w[2 * l]     = iq1_word(static_cast<u32>(gp1), neg);
            w[2 * l + 1] = iq1_word(static_cast<u32>(gp1 >> 32), neg);
        }
        s[0] = s[1] = half_at(b) * 0.125f * static_cast<float>(2 * ((qhv >> 12) & 7u) + 1);
    }
};

struct Iq1M {
    static constexpr int bytes = 56;
    static constexpr bool halves = true;
    __device__ __forceinline__ static void decode(const u8* b, int g, const IqTables& tb, int (&w)[8], float (&s)[2]) {
        const u16 sc0 = load_u<u16>(b + 48);
        const u16 sc1 = load_u<u16>(b + 50);
        const u16 sc2 = load_u<u16>(b + 52);
        const u16 sc3 = load_u<u16>(b + 54);
        const u16 d_u16 = static_cast<u16>((sc0 >> 12) | ((sc1 >> 8) & 0x00F0u) |
                                           ((sc2 >> 4) & 0x0F00u) | (sc3 & 0xF000u));
        const float d = half_from_u16(d_u16) * 0.125f;
        const u16 scg = load_u<u16>(b + 48 + (g >> 1) * 2);
        const int shift = 6 * (g & 1);
        s[0] = d * static_cast<float>(2 * ((scg >> shift) & 7u) + 1);
        s[1] = d * static_cast<float>(2 * ((scg >> (shift + 3)) & 7u) + 1);
        const u32 qs4 = load_u<u32>(b + 4 * g);
        const u32 qh0 = b[32 + 2 * g];
        const u32 qh1 = b[33 + 2 * g];
        const u32 idx[4] = {
            ((qs4 >>  0) & 255u) | ((qh0 << 8) & 0x700u),
            ((qs4 >>  8) & 255u) | ((qh0 << 4) & 0x700u),
            ((qs4 >> 16) & 255u) | ((qh1 << 8) & 0x700u),
            ((qs4 >> 24) & 255u) | ((qh1 << 4) & 0x700u),
        };
        const bool neg[4] = {
            (qh0 & 0x08u) != 0, (qh0 & 0x80u) != 0,
            (qh1 & 0x08u) != 0, (qh1 & 0x80u) != 0,
        };
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const u64 gp1 = tb.iq1s[idx[l]];
            w[2 * l]     = iq1_word(static_cast<u32>(gp1), neg[l]);
            w[2 * l + 1] = iq1_word(static_cast<u32>(gp1 >> 32), neg[l]);
        }
    }
};

struct Iq2Xxs {
    static constexpr int bytes = 66;
    static constexpr bool halves = false;
    __device__ __forceinline__ static void decode(const u8* b, int g, const IqTables& tb, int (&w)[8], float (&s)[2]) {
        const u32 idx4 = load_u<u32>(b + 2 + 8 * g);
        const u32 aux  = load_u<u32>(b + 6 + 8 * g);
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const u64 m = tb.iq2xxs[(idx4 >> (8 * l)) & 255u];
            const u32 bits = c_ksigns[(aux >> (7 * l)) & 127u];
            w[2 * l]     = with_signs(static_cast<u32>(m), bits);
            w[2 * l + 1] = with_signs(static_cast<u32>(m >> 32), bits >> 4);
        }
        s[0] = s[1] = half_at(b) * 0.25f * (0.5f + static_cast<float>(aux >> 28));
    }
};

struct Iq2Xs {
    static constexpr int bytes = 74;
    static constexpr bool halves = true;
    __device__ __forceinline__ static void decode(const u8* b, int g, const IqTables& tb, int (&w)[8], float (&s)[2]) {
        const u64 q4 = load_u<u64>(b + 2 + 8 * g);
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const u32 qv = static_cast<u32>((q4 >> (16 * l)) & 0xFFFFu);
            const u64 m = tb.iq2xs[qv & 511u];
            const u32 bits = c_ksigns[qv >> 9];
            w[2 * l]     = with_signs(static_cast<u32>(m), bits);
            w[2 * l + 1] = with_signs(static_cast<u32>(m >> 32), bits >> 4);
        }
        const float d = half_at(b) * 0.25f;
        const u32 sc = b[66 + g];
        s[0] = d * (0.5f + static_cast<float>(sc & 15u));
        s[1] = d * (0.5f + static_cast<float>(sc >> 4));
    }
};

struct Iq2S {
    static constexpr int bytes = 82;
    static constexpr bool halves = true;
    __device__ __forceinline__ static void decode(const u8* b, int g, const IqTables& tb, int (&w)[8], float (&s)[2]) {
        const u32 low = load_u<u32>(b + 2 + 4 * g);
        const u32 signs = load_u<u32>(b + 34 + 4 * g);
        const u32 high = b[66 + g];
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const u64 m = tb.iq2s[((low >> (8 * l)) & 255u) | ((high << (8 - 2 * l)) & 0x300u)];
            const u32 bits = signs >> (8 * l);
            w[2 * l]     = with_signs(static_cast<u32>(m), bits);
            w[2 * l + 1] = with_signs(static_cast<u32>(m >> 32), bits >> 4);
        }
        const float d = half_at(b) * 0.25f;
        const u32 sc = b[74 + g];
        s[0] = d * (0.5f + static_cast<float>(sc & 15u));
        s[1] = d * (0.5f + static_cast<float>(sc >> 4));
    }
};

struct Iq3Xxs {
    static constexpr int bytes = 98;
    static constexpr bool halves = false;
    __device__ __forceinline__ static void decode(const u8* b, int g, const IqTables& tb, int (&w)[8], float (&s)[2]) {
        const u64 points = load_u<u64>(b + 2 + 8 * g);
        const u32 packed = load_u<u32>(b + 66 + 4 * g);
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const u32 bits = c_ksigns[(packed >> (7 * l)) & 127u];
            w[2 * l]     = with_signs(tb.iq3xxs[(points >> (16 * l)) & 255u], bits);
            w[2 * l + 1] = with_signs(tb.iq3xxs[(points >> (16 * l + 8)) & 255u], bits >> 4);
        }
        s[0] = s[1] = half_at(b) * 0.5f * (0.5f + static_cast<float>(packed >> 28));
    }
};

struct Iq3S {
    static constexpr int bytes = 110;
    static constexpr bool halves = false;
    __device__ __forceinline__ static void decode(const u8* b, int g, const IqTables& tb, int (&w)[8], float (&s)[2]) {
        const u64 points = load_u<u64>(b + 2 + 8 * g);
        const u32 high = b[66 + g];
        const u32 signs = load_u<u32>(b + 74 + 4 * g);
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const u32 bits = signs >> (8 * l);
            w[2 * l]     = with_signs(tb.iq3s[((points >> (16 * l)) & 255u) | ((high << (8 - 2 * l)) & 256u)], bits);
            w[2 * l + 1] = with_signs(tb.iq3s[((points >> (16 * l + 8)) & 255u) | ((high << (7 - 2 * l)) & 256u)], bits >> 4);
        }
        s[0] = s[1] = half_at(b) * static_cast<float>(1 + 2 * ((b[106 + (g >> 1)] >> (4 * (g & 1))) & 15));
    }
};

template <class Block>
__device__ __forceinline__ float product(const int (&w)[8], const float (&s)[2], const int (&a)[8]) {
    int first = 0, second = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        first  = dot4(a[i],     w[i],     first);
        second = dot4(a[i + 4], w[i + 4], second);
    }
    return Block::halves ? s[0] * first + s[1] * second : s[0] * (first + second);
}

template <int K>
struct Local {
    int words[G][K / 4];
    float scale[G][K / 32];

    template <class At>
    __device__ __forceinline__ void fill(const signed char* q, const float* s, int count, At at) {
        const int tid = threadIdx.x;
        for (int j = 0; j < count; ++j) {
            const size_t row = at(j);
            const int* from = reinterpret_cast<const int*>(q + row * K);
            for (int i = tid; i < K / 4; i += 256) words[j][i] = from[i];
            if (tid < K / 32) scale[j][tid] = s[row * (K / 32) + tid];
        }
        __syncthreads();
    }
};

struct Place {
    const int* route;
    int slot, count, column;
    __device__ __forceinline__ Place(const Entry* entries, const int* members, int wg, int groups, int columns) {
        const Entry e = entries[wg / groups];
        const int unit = e.index * groups + wg % groups;
        const int at = (unit % e.chunks) * G;
        route  = members + e.first + at;
        slot   = e.slot;
        count  = min(G, e.count - at);
        column = (unit / e.chunks) * (columns / groups);
    }
};

template <class Block, bool Full>
__device__ __forceinline__ void swiglu_fused_body(
    const int* route, int n, int first, const u8* gate, const u8* up, const IqTables& tb,
    float* hidden, const Local<2048>& x) {
    constexpr int columns = 512, groups = 64, row = (groups / 8) * Block::bytes, span = columns / kSwigluGroups;
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    for (int m = 0; m < span / (8 * E); ++m) {
        const int column = first + (m * 8 + wave) * E;
        float g[E * G] = {}, u[E * G] = {};
        for (int group = lane; group < groups; group += 32) {
            int gw[E][8], uw[E][8];
            float gs[E][2], us[E][2];
#pragma unroll
            for (int c = 0; c < E; ++c) {
                const size_t blk = static_cast<size_t>(column + c) * row + (group >> 3) * Block::bytes;
                Block::decode(gate + blk, group & 7, tb, gw[c], gs[c]);
                Block::decode(up   + blk, group & 7, tb, uw[c], us[c]);
            }
#pragma unroll
            for (int j = 0; j < G; ++j) {
                if (!Full && j >= n) continue;
                int a[8];
                __builtin_memcpy(a, x.words[j] + group * 8, 32);
                const float sc = x.scale[j][group];
#pragma unroll
                for (int c = 0; c < E; ++c) {
                    g[c * G + j] += sc * product<Block>(gw[c], gs[c], a);
                    u[c * G + j] += sc * product<Block>(uw[c], us[c], a);
                }
            }
        }
        const float a = scatter<32, E * G>(g, lane);
        const float b = scatter<32, E * G>(u, lane);
        const int mine = owner<E * G>(lane), j = mine % G;
        if (lane < E * G && j < n) {
            hidden[static_cast<size_t>(route[j]) * columns + column + mine / G] = a * sigmoid_f(a) * b;
        }
    }
}

// Single-matrix 2048->512 for mixed gate_fmt != up_fmt layers: mode=0 writes silu(gate), mode=1 multiplies by up.
template <class Block, bool Full>
__device__ __forceinline__ void mat512_body(
    const int* route, int n, int first, const u8* mat, const IqTables& tb,
    float* hidden, const Local<2048>& x, int mode) {
    constexpr int columns = 512, groups = 64, row = (groups / 8) * Block::bytes, span = columns / kSwigluGroups;
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    for (int m = 0; m < span / (8 * E); ++m) {
        const int column = first + (m * 8 + wave) * E;
        float acc[E * G] = {};
        for (int group = lane; group < groups; group += 32) {
            int w[E][8];
            float ws[E][2];
#pragma unroll
            for (int c = 0; c < E; ++c) {
                const size_t blk = static_cast<size_t>(column + c) * row + (group >> 3) * Block::bytes;
                Block::decode(mat + blk, group & 7, tb, w[c], ws[c]);
            }
#pragma unroll
            for (int j = 0; j < G; ++j) {
                if (!Full && j >= n) continue;
                int a[8];
                __builtin_memcpy(a, x.words[j] + group * 8, 32);
                const float sc = x.scale[j][group];
#pragma unroll
                for (int c = 0; c < E; ++c) acc[c * G + j] += sc * product<Block>(w[c], ws[c], a);
            }
        }
        const float v = scatter<32, E * G>(acc, lane);
        const int mine = owner<E * G>(lane), j = mine % G;
        if (lane < E * G && j < n) {
            float* dst = hidden + static_cast<size_t>(route[j]) * columns + column + mine / G;
            if (mode == 0) *dst = v * sigmoid_f(v);
            else *dst *= v;
        }
    }
}

template <class Block, bool Full>
__device__ __forceinline__ void project_body(
    const int* route, int n, int first, const u8* down, const IqTables& tb,
    const float* coefficients, float* part, const Local<512>& x) {
    constexpr int columns = 2048, groups = 16, row = (groups / 8) * Block::bytes, span = columns / kProjectGroups;
    const int group = threadIdx.x & 15, half = threadIdx.x >> 4;
    int a[G][8];
    float sc[G];
#pragma unroll
    for (int j = 0; j < G; ++j) {
        if (!Full && j >= n) continue;
        __builtin_memcpy(a[j], x.words[j] + group * 8, 32);
        sc[j] = x.scale[j][group] * coefficients[route[j]];
    }
    down += (group >> 3) * Block::bytes;
    const int mine = owner<16>(group);
    for (int m = 0; m < span / (16 * E); ++m) {
        const int column = first + (m * 16 + half) * E;
        int w[E][8];
        float ws[E][2], v[E * G] = {};
#pragma unroll
        for (int c = 0; c < E; ++c) {
            Block::decode(down + static_cast<size_t>(column + c) * row, group & 7, tb, w[c], ws[c]);
        }
#pragma unroll
        for (int j = 0; j < G; ++j) {
            if (!Full && j >= n) continue;
#pragma unroll
            for (int c = 0; c < E; ++c) v[c * G + j] = sc[j] * product<Block>(w[c], ws[c], a[j]);
        }
#pragma unroll
        for (int i = 0; i < E * G; i += 16) {
            const float sum = scatter<16, 16>(v + i, group);
            const int j = (i + mine) % G;
            if (j < n) part[static_cast<size_t>(route[j]) * columns + column + (i + mine) / G] = sum;
        }
    }
}

}  // namespace

extern "C" __global__ void GROUP q4m_quantize_q8(
    const float* __restrict__ x, signed char* __restrict__ q, float* __restrict__ s, size_t total_groups) {
    const int lane = threadIdx.x & 31;
    const size_t group = static_cast<size_t>(blockIdx.x) * 8 + (threadIdx.x >> 5);
    if (group >= total_groups) return;
    const float v = x[group * 32 + lane];
    float most = fabsf(v);
    for (int o = 16; o; o >>= 1) most = fmaxf(most, __shfl_xor(most, o, 32));
    const float scale = most > 1e-12f ? (most / 127.0f) : 0.0f;
    q[group * 32 + lane] = scale == 0.0f ? 0 : static_cast<signed char>(rintf(v / scale));
    if (!lane) s[group] = scale;
}

extern "C" __global__ void GROUP q4m_add_routes(
    const float* __restrict__ part, float* __restrict__ out, int tokens) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = static_cast<size_t>(tokens) * 2048;
    if (i >= total) return;
    const size_t token = i / 2048, col = i % 2048;
    float sum = part[token * 8 * 2048 + col];
#pragma unroll
    for (int r = 1; r < 8; ++r) sum += part[(token * 8 + r) * 2048 + col];
    out[i] = sum;
}

#define DEFINE_IQ_KERNELS(tag, Block)                                                                                \
extern "C" __global__ void GROUP q4m_swiglu_##tag(                                                                   \
    const Entry* __restrict__ entries, const int* __restrict__ members,                                              \
    const u8* __restrict__ gate, const u8* __restrict__ up, size_t stride,                                           \
    IqTables tb, const signed char* __restrict__ q, const float* __restrict__ s,                                     \
    float* __restrict__ hidden, int wg0) {                                                                           \
    __shared__ Local<2048> x;                                                                                        \
    const Place p(entries, members, wg0 + static_cast<int>(blockIdx.x), kSwigluGroups, 512);                         \
    x.fill(q, s, p.count, [&](int j) { return static_cast<size_t>(p.route[j] >> 3); });                              \
    gate += static_cast<size_t>(p.slot) * stride;                                                                    \
    up   += static_cast<size_t>(p.slot) * stride;                                                                    \
    if (p.count == G) swiglu_fused_body<Block, true>(p.route, G, p.column, gate, up, tb, hidden, x);                 \
    else              swiglu_fused_body<Block, false>(p.route, p.count, p.column, gate, up, tb, hidden, x);          \
}                                                                                                                    \
extern "C" __global__ void GROUP q4m_mat512_##tag(                                                                   \
    const Entry* __restrict__ entries, const int* __restrict__ members,                                              \
    const u8* __restrict__ mat, size_t stride, IqTables tb,                                                          \
    const signed char* __restrict__ q, const float* __restrict__ s,                                                  \
    float* __restrict__ hidden, int mode, int wg0) {                                                                 \
    __shared__ Local<2048> x;                                                                                        \
    const Place p(entries, members, wg0 + static_cast<int>(blockIdx.x), kSwigluGroups, 512);                         \
    x.fill(q, s, p.count, [&](int j) { return static_cast<size_t>(p.route[j] >> 3); });                              \
    mat += static_cast<size_t>(p.slot) * stride;                                                                     \
    if (p.count == G) mat512_body<Block, true>(p.route, G, p.column, mat, tb, hidden, x, mode);                      \
    else              mat512_body<Block, false>(p.route, p.count, p.column, mat, tb, hidden, x, mode);               \
}                                                                                                                    \
extern "C" __global__ void GROUP q4m_project_##tag(                                                                  \
    const Entry* __restrict__ entries, const int* __restrict__ members,                                              \
    const u8* __restrict__ down, size_t stride, IqTables tb,                                                         \
    const signed char* __restrict__ q, const float* __restrict__ s,                                                  \
    const float* __restrict__ coef, float* __restrict__ part, int wg0) {                                             \
    __shared__ Local<512> x;                                                                                         \
    const Place p(entries, members, wg0 + static_cast<int>(blockIdx.x), kProjectGroups, 2048);                       \
    x.fill(q, s, p.count, [&](int j) { return static_cast<size_t>(p.route[j]); });                                   \
    down += static_cast<size_t>(p.slot) * stride;                                                                    \
    if (p.count == G) project_body<Block, true>(p.route, G, p.column, down, tb, coef, part, x);                      \
    else              project_body<Block, false>(p.route, p.count, p.column, down, tb, coef, part, x);               \
}

DEFINE_IQ_KERNELS(iq1s,   Iq1S)
DEFINE_IQ_KERNELS(iq1m,   Iq1M)
DEFINE_IQ_KERNELS(iq2xxs, Iq2Xxs)
DEFINE_IQ_KERNELS(iq2xs,  Iq2Xs)
DEFINE_IQ_KERNELS(iq2s,   Iq2S)
DEFINE_IQ_KERNELS(iq3xxs, Iq3Xxs)
DEFINE_IQ_KERNELS(iq3s,   Iq3S)
