// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.

/// \file mtp_ops.cc
/// \brief Single-core vector/elementwise NPU operation kernel for the Gemma4 MTP assistant.
///
/// Streams fixed 4096-BF16 packets (x, aux -> y) on compute tile (0, 2).
///
/// RTP layout (assigned at compute-tile address 4128 via use_address=4096, guarded by lock 6 -> hardware ID 54):
///   - rtp[0]: opcode:
///       0 = rms_norm       per-segment RMSNorm over `dim` elements using scale `aux[0..dim-1]`
///       1 = rope           NeoX half-rotation RoPE (`aux` = [cos[dim/2], sin[dim/2]])
///       2 = gelu_mul       gelu_pytorch_tanh(x) * aux with BF16 activation boundary
///       3 = softmax        prefix softmax over [0, length), zero-padded to 4096
///       4 = add            elementwise x + aux
///       5 = scale          elementwise x * aux[0]
///       6 = top_centroids  top-32 indices packed as uint16 words into y[0..31]
///       7 = base_head_norm Gemma4 final RMSNorm matching lm_head_npu_bin/kernel/qmm.cc
///   - rtp[1]: length (active elements, <= 4096)
///   - rtp[2]: dim    (segment or head dimension)
///
/// Hardware lock IDs (compute-tile base 48 + local lock_id):
///   - 48 / 49: x producer / consumer
///   - 50 / 51: aux producer / consumer
///   - 52 / 53: y producer / consumer
///   - 54:      host RTP doorbell

#include <aie_api/aie.hpp>
#include "flm_rsqrt.h"

namespace {
// Matches Gemma4/lm_head_npu_bin/kernel/qmm.cc so the assistant sees the exact
// post-norm backbone hidden state consumed by the target LM head.
void base_head_norm(bfloat16* x, bfloat16* w, bfloat16* y, int dim) {
    aie::accum<accfloat, 16> squares = aie::zeros<accfloat>();
    for (int i = 0; i < dim; i += 16)
        squares = aie::mac_square(squares, aie::load_v<16>(x + i));
    float sum = aie::reduce_add(squares.to_vector<float>()) * (1.f / float(dim)) + 1e-6f;
    const float inv = flm_rsqrt(sum);
    for (int i = 0; i < dim; i += 16) {
        aie::vector<float, 16> scaled = aie::mul(aie::load_v<16>(x + i), aie::load_v<16>(w + i));
        aie::vector<bfloat16, 16> result = aie::mul(scaled, inv);
        aie::store_v(y + i, result);
    }
}

// IEEE-754 round-to-nearest-even (RNE) float32 -> BF16.
bfloat16 round_bf16(float value) {
    unsigned bits = *reinterpret_cast<unsigned*>(&value);
    unsigned short word = static_cast<unsigned short>((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
    return *reinterpret_cast<bfloat16*>(&word);
}

// Scalar exp(x) for x <= 0 via range reduction x = n * ln(2) + r, |r| <= ln(2) / 2.
float exponential(float x) {
    if (x < -88.f)
        return 0.f;
    if (x > 0.f)
        x = 0.f;
    float z = x * 1.4426950408889634f;
    int n = int(z + (z < 0.f ? -.5f : .5f));
    float r = x - float(n) * .6931471805599453f;
    float p =
        1.f + r * (1.f + r * (.5f + r * (.1666666667f + r * (.0416666667f + r * (.0083333333f + r * .0013888889f)))));
    unsigned exponent = unsigned(n + 127) << 23;
    float scale = *reinterpret_cast<float*>(&exponent);
    return p * scale;
}

// tanh(x) = sign(x) * (1 - exp(-2|x|)) / (1 + exp(-2|x|)) for GELU-tanh.
float hyperbolic(float x) {
    bool negative = x < 0;
    float a = negative ? -x : x;
    float e = exponential(-2.f * a);
    float t = (1.f - e) * aie::inv(1.f + e);
    return negative ? -t : t;
}
} // namespace

extern "C" void mtp_ops(bfloat16* x, bfloat16* aux, bfloat16* y, int* rtp) {
    acquire_greater_equal(54, 1);
    acquire_greater_equal(49, 1);
    acquire_greater_equal(51, 1);
    acquire_greater_equal(52, 1);
    const int op = rtp[0];
    const int length = rtp[1];
    const int dim = rtp[2];
    if (op == 7) {
        base_head_norm(x, aux, y, dim);
    } else if (op == 0) {
        // Ordered scalar sum-of-squares + vectorized FP32 scaling + per-lane RNE BF16.
        for (int start = 0; start < length; start += dim) {
            float sum = 0;
            for (int i = 0; i < dim; ++i)
                sum += float(x[start + i]) * float(x[start + i]);
            float inv = flm_rsqrt(sum * aie::inv(float(dim)) + 1e-6f);
            int i = 0;
            for (; i + 16 <= dim; i += 16) {
                aie::accum<accfloat, 16> inputs, weights;
                inputs.from_vector(aie::load_v<16>(x + start + i));
                weights.from_vector(aie::load_v<16>(aux + i));
                aie::vector<float, 16> normalized = aie::mul(inputs.to_vector<float>(), inv);
                aie::vector<float, 16> weighted = aie::mul(normalized, weights.to_vector<float>());
                alignas(64) float values[16];
                aie::store_v(values, weighted);
                [[clang::loop_unroll(full)]]
                for (int lane = 0; lane < 16; ++lane)
                    y[start + i + lane] = round_bf16(values[lane]);
            }
            for (; i < dim; ++i)
                y[start + i] = round_bf16(float(x[start + i]) * inv * float(aux[i]));
        }
    } else if (op == 1) {
        // NeoX half-rotation RoPE; aux holds cos[0..dim/2-1] followed by sin[0..dim/2-1].
        for (int start = 0; start < length; start += dim)
            for (int i = 0; i < dim / 2; ++i) {
                float left = float(x[start + i]), right = float(x[start + dim / 2 + i]);
                float c = float(aux[i]), s = float(aux[dim / 2 + i]);
                y[start + i] = round_bf16(left * c - right * s);
                y[start + dim / 2 + i] = round_bf16(right * c + left * s);
            }
    } else if (op == 2) {
        // gelu_pytorch_tanh(gate) * up with intermediate BF16 rounding on the GELU output.
        for (int i = 0; i < length; ++i) {
            float a = float(x[i]);
            bfloat16 gelu = round_bf16(.5f * a * (1.f + hyperbolic(.7978845608028654f * (a + .044715f * a * a * a))));
            y[i] = round_bf16(float(gelu) * float(aux[i]));
        }
    } else if (op == 3) {
        // Softmax over active prefix [0, length); tail slots zeroed to prevent padding mass.
        float maximum = float(x[0]);
        for (int i = 1; i < length; ++i)
            if (float(x[i]) > maximum)
                maximum = float(x[i]);
        float sum = 0;
        for (int i = 0; i < length; ++i)
            sum += exponential(float(x[i]) - maximum);
        float inv = aie::inv(sum);
        for (int i = 0; i < 4096; ++i)
            y[i] = i < length ? round_bf16(exponential(float(x[i]) - maximum) * inv) : round_bf16(0.f);
    } else if (op == 4) {
        for (int i = 0; i < length; ++i)
            y[i] = round_bf16(float(x[i]) + float(aux[i]));
    } else if (op == 5) {
        for (int i = 0; i < length; ++i)
            y[i] = round_bf16(float(x[i]) * float(aux[0]));
    } else if (op == 6) {
        // Top-32 centroid selection; indices are stored as raw uint16 words in y[0..31].
        int selected[32];
        for (int j = 0; j < 32; ++j) {
            int best = -1;
            float value = -3.402823466e38f;
            for (int i = 0; i < length; ++i) {
                bool seen = false;
                for (int prev = 0; prev < j; ++prev)
                    if (selected[prev] == i)
                        seen = true;
                if (!seen && (best < 0 || float(x[i]) > value)) {
                    best = i;
                    value = float(x[i]);
                }
            }
            selected[j] = best;
            reinterpret_cast<unsigned short*>(y)[j] = static_cast<unsigned short>(best);
        }
    }
    release(48, 1);
    release(50, 1);
    release(53, 1);
}
