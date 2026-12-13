// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.

/// \file mtp_attention.cc
/// \brief Four-head NPU attention kernel for the Gemma4 MTP assistant.
///
/// Four columns run in parallel, one compute tile per query head (heads 0..3). Each
/// invocation executes a single head end-to-end against the frozen target KV cache:
///   1. QK^T projection -> BF16 scores (ordered FP32 MAC + RNE rounding)
///   2. Numerically stable softmax over [0, length) -> BF16 probabilities (zero-padded to width)
///   3. P * V projection -> BF16 head output (zero-padded to 512 elements for fixed DMA width)
///
/// RTP layout (assigned at compute-tile address 4128 via use_address=4096, guarded by lock 6):
///   - rtp[0]: length (valid KV sequence length, 1..1024)
///   - rtp[1]: dim    (head dimension: 256 for sliding layers 0..2, 512 for full layer 3)
///
/// Compute-tile local locks (hardware ID = local lock_id + 48):
///   - 0 / 1: query input ping-pong producer / consumer (512 BF16)
///   - 2 / 3: streamed K then V tile ping-pong producer / consumer (256 x 32 BF16 per tile)
///   - 4 / 5: head output ping-pong producer / consumer (512 BF16)
///   - 6:     host RTP doorbell (acquired once per invocation)

#include <aie_api/aie.hpp>

namespace {
constexpr int kComputeLockBase = 48;

inline void wait_lock(int id) {
    acquire_greater_equal(id + kComputeLockBase, 1);
}

inline void give_lock(int id) {
    release(id + kComputeLockBase, 1);
}

// IEEE-754 round-to-nearest-even (RNE) float32 -> BF16.
bfloat16 round_bf16(float value) {
    unsigned bits = *reinterpret_cast<unsigned*>(&value);
    unsigned short word = static_cast<unsigned short>((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
    return *reinterpret_cast<bfloat16*>(&word);
}

// Scalar exp(x) for x <= 0 via range reduction x = n * ln(2) + r, |r| <= ln(2) / 2,
// evaluated with a 6th-order polynomial to avoid libm overhead on the AIE scalar unit.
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
} // namespace

extern "C" void mtp_attention(bfloat16* xp, bfloat16* xq, bfloat16* wp, bfloat16* wq, bfloat16* yp, bfloat16* yq,
                              bfloat16* query, bfloat16* probabilities, float* accumulator, int* rtp) {
    // Peano CDO does not zero .bss across context loads; keep ping-pong state in .data.
    static bool xping __attribute__((section(".data"))) = false;
    static bool wping __attribute__((section(".data"))) = false;
    static bool yping __attribute__((section(".data"))) = false;

    wait_lock(6);
    wait_lock(1);
    xping = !xping;
    auto* x = xping ? xp : xq;
    for (int i = 0; i < 512; i += 32)
        aie::store_v(query + i, aie::load_v<32>(x + i));
    give_lock(0);

    const int length = rtp[0];
    const int dim = rtp[1];
    // QK streams K in 128-row (4 x 32) host chunks; PV streams V in 256-token K-blocks.
    const int score_rows = (length + 127) / 128 * 128;
    const int width = (length + 255) / 256 * 256;

    // Stage 1: QK^T scores (one 32-token score block per outer iteration).
    for (int block = 0; block < score_rows / 32; ++block) {
        aie::accum<accfloat, 32> acc;
        acc.from_vector(aie::zeros<float, 32>());
        for (int kb = 0; kb < dim / 256; ++kb) {
            wait_lock(3);
            wping = !wping;
            auto* w = wping ? wp : wq;
            for (int k = 0; k < 256; ++k)
                acc = aie::mac(acc, aie::load_v<32>(w + k * 32), query[kb * 256 + k]);
            give_lock(2);
        }
        aie::store_v(accumulator, acc.to_vector<float>());
        for (int i = 0; i < 32; ++i)
            probabilities[block * 32 + i] = round_bf16(accumulator[i]);
    }

    // Stage 2: Softmax over valid prefix [0, length); zero-pad [length, width) for PV.
    float maximum = float(probabilities[0]);
    for (int i = 1; i < length; ++i)
        if (float(probabilities[i]) > maximum)
            maximum = float(probabilities[i]);
    float sum = 0;
    for (int i = 0; i < length; ++i)
        sum += exponential(float(probabilities[i]) - maximum);
    const float inv = aie::inv(sum);
    for (int i = 0; i < width; ++i)
        probabilities[i] =
            i < length ? round_bf16(exponential(float(probabilities[i]) - maximum) * inv) : round_bf16(0.f);

    // Stage 3: P * V accumulation (one 32-channel output block per outer iteration).
    wait_lock(4);
    yping = !yping;
    auto* y = yping ? yp : yq;
    for (int block = 0; block < dim / 32; ++block) {
        aie::accum<accfloat, 32> acc;
        acc.from_vector(aie::zeros<float, 32>());
        for (int kb = 0; kb < width / 256; ++kb) {
            wait_lock(3);
            wping = !wping;
            auto* w = wping ? wp : wq;
            for (int k = 0; k < 256; ++k)
                acc = aie::mac(acc, aie::load_v<32>(w + k * 32), probabilities[kb * 256 + k]);
            give_lock(2);
        }
        aie::store_v(accumulator, acc.to_vector<float>());
        for (int i = 0; i < 32; ++i)
            y[block * 32 + i] = round_bf16(accumulator[i]);
    }

    // Deterministic zero tail for dim=256 sliding layers (DMA transfers fixed 512 BF16).
    for (int i = dim; i < 512; ++i)
        y[i] = bfloat16(0.f);
    give_lock(5);
}
