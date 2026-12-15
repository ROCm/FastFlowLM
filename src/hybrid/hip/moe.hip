/// \file moe.hip
/// \brief Direct F32 reference for the three admitted regions. One workgroup per dot product.
#include <hip/hip_runtime.h>
#include "dispatch.hpp"
#include "packed.hpp"

namespace flm::hybrid::v1::hip_moe {
namespace {
constexpr unsigned lanes = 128;

__device__ float checked(const Dispatch& a, float x) {
    if (isfinite(x)) return x;
    atomicExch(a.invalid, 1u);
    return 0.f; // the ticket will fail; keep subsequent indexing well-defined
}

// Fixed tree. Only lane zero consumes the result, including on repeated calls.
__device__ float2 sum(float2 pair) {
    __shared__ float2 tile[lanes];
    const unsigned i = threadIdx.x;
    tile[i] = pair;
    for (unsigned half = lanes / 2; half; half /= 2) {
        __syncthreads();
        if (i < half) {
            tile[i].x += tile[i + half].x;
            tile[i].y += tile[i + half].y;
        }
    }
    __syncthreads(); // all reads of tile[1] must finish before the next slot reuses it
    return i == 0 ? tile[0] : pair;
}

__device__ float sigmoid(float x) { return 1.f / (1.f + expf(-x)); }

__global__ void logits(Dispatch a) {
    const unsigned e = blockIdx.x, t = blockIdx.y;
    const auto* w = e == a.experts ? a.scalar : a.router + e * a.d;
    float value = 0;
    for (unsigned i = threadIdx.x; i < a.d; i += lanes) value += a.x[t * a.d + i] * w[i];
    const float dot = sum(make_float2(value, 0)).x;
    if (!threadIdx.x) {
        const float score = checked(a, dot);
        if (e == a.experts) a.g[t] = sigmoid(score);
        else a.scores[t * a.experts + e] = score;
    }
}

// One sequential decision per row. Strict '>' in ascending ID order keeps
// exact ties stable, including ties produced by the F32 softmax itself.
__global__ void select_experts(Dispatch a) {
    const unsigned t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= a.rows) return;
    auto* scores = a.scores + t * a.experts;
    auto* picks = a.picks + t * a.k;
    float peak = scores[0], total = 0, selected = 0;
    for (unsigned e = 1; e < a.experts; ++e) peak = fmaxf(peak, scores[e]);
    for (unsigned e = 0; e < a.experts; ++e) {
        scores[e] = expf(scores[e] - peak);
        total += scores[e];
    }
    for (unsigned e = 0; e < a.experts; ++e) scores[e] /= total;
    for (unsigned j = 0; j < a.k; ++j) {
        unsigned best = 0;
        for (unsigned e = 1; e < a.experts; ++e) if (scores[e] > scores[best]) best = e;
        picks[j] = {best, scores[best]};
        selected += scores[best];
        scores[best] = -1;
    }
    for (unsigned j = 0; j < a.k; ++j) picks[j].weight /= selected;
}

__global__ void expand(Dispatch a) {
    const unsigned h = blockIdx.x, slot = blockIdx.y;
    const bool routed = a.picks != nullptr;
    const unsigned t = routed ? slot / a.k : slot;
    const unsigned row = routed ? a.picks[slot].id * a.f + h : h;
    const unsigned pitch = routed ? a.d / 256 * 144 : a.d / 32 * 34;
    const auto* gate = a.gate + row * pitch;
    const auto* up = a.up + row * pitch;
    auto pair = make_float2(0, 0);
    for (unsigned i = threadIdx.x; i < a.d; i += lanes) {
        const float x = a.x[t * a.d + i];
        pair.x += x * (routed ? kquant<false>(gate, i) : q8(gate, i));
        pair.y += x * (routed ? kquant<false>(up, i) : q8(up, i));
    }
    pair = sum(pair);
    if (!threadIdx.x) a.hidden[slot * a.f + h] = checked(a, pair.x * sigmoid(pair.x) * pair.y);
}

__global__ void project(Dispatch a) {
    const unsigned c = blockIdx.x, t = blockIdx.y;
    const bool routed = a.picks != nullptr;
    const unsigned count = routed ? a.k : 1;
    const unsigned pitch = routed ? a.f / 256 * 176 : a.f / 32 * 34;
    float value = 0;
    for (unsigned j = 0; j < count; ++j) {
        const unsigned slot = t * count + j;
        const unsigned row = routed ? a.picks[slot].id * a.d + c : c;
        const auto* w = a.down + row * pitch;
        float partial = 0;
        for (unsigned i = threadIdx.x; i < a.f; i += lanes)
            partial += a.hidden[slot * a.f + i] * (routed ? kquant<true>(w, i) : q8(w, i));
        const float dot = sum(make_float2(partial, 0)).x;
        if (!threadIdx.x) value += routed ? dot * a.picks[slot].weight : dot;
    }
    if (!threadIdx.x) {
        float* result = routed ? a.r : (a.s ? a.s : a.y);
        result[t * a.d + c] = checked(a, value);
    }
}

__global__ void combine(Dispatch a) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < a.rows * a.d) a.y[i] = checked(a, a.r[i] + a.g[i / a.d] * a.s[i]);
}
} // namespace

hipError_t enqueue(const Dispatch& a, hipStream_t stream, unsigned& kernels) {
    if (!a.hidden) {
        combine<<<(a.d * a.rows + lanes - 1) / lanes, lanes, 0, stream>>>(a);
        ++kernels;
        return hipGetLastError();
    }
    if (a.picks) {
        logits<<<dim3(a.experts + 1, a.rows), lanes, 0, stream>>>(a);
        ++kernels;
        if (auto err = hipGetLastError(); err != hipSuccess) return err;
        select_experts<<<(a.rows + lanes - 1) / lanes, lanes, 0, stream>>>(a);
        ++kernels;
        if (auto err = hipGetLastError(); err != hipSuccess) return err;
    }
    expand<<<dim3(a.f, a.rows * (a.picks ? a.k : 1)), lanes, 0, stream>>>(a);
    ++kernels;
    if (auto err = hipGetLastError(); err != hipSuccess) return err;
    project<<<dim3(a.d, a.rows), lanes, 0, stream>>>(a);
    ++kernels;
    return hipGetLastError();
}
} // namespace flm::hybrid::v1::hip_moe
