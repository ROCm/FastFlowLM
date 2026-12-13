// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.

/// \file mtp_projection.cc
/// \brief Ordered BF16 matrix-vector projection kernel for the Gemma4 MTP assistant.
///
/// Each compute tile produces 32 output channels per N-block from BF16 weights packed in
/// `n32_k256_kmajor` ([N/32, K/256, 256, 32]) order. Four columns run in parallel (one
/// compute tile per column).
///
/// RTP layout (assigned at compute-tile address 4128 via use_address=4096, guarded by lock 6):
///   - rtp[0]: k_blocks (K / 256)
///   - rtp[1]: n_blocks (number of 32-row output blocks assigned to this column)
///
/// Compute-tile local locks (hardware ID = local lock_id + 48):
///   - 0 / 1: input ping-pong producer / consumer (256 BF16 per K-block)
///   - 2 / 3: weight ping-pong producer / consumer (256 x 32 BF16 per K-block)
///   - 4 / 5: output ping-pong producer / consumer (32 BF16 per N-block)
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
} // namespace

extern "C" void mtp_projection(bfloat16* input_ping, bfloat16* input_pong, bfloat16* weight_ping, bfloat16* weight_pong,
                               bfloat16* output_ping, bfloat16* output_pong, float* accumulator, int* rtp) {
    // Peano CDO does not zero .bss across context loads; keep ping-pong state in .data.
    static bool x_ping __attribute__((section(".data"))) = false;
    static bool w_ping __attribute__((section(".data"))) = false;
    static bool y_ping __attribute__((section(".data"))) = false;

    wait_lock(6);
    const int k_blocks = rtp[0];
    const int n_blocks = rtp[1];

    for (int nb = 0; nb < n_blocks; ++nb) {
        aie::accum<accfloat, 32> acc;
        acc.from_vector(aie::zeros<float, 32>());

        // Accumulate in FP32 across all K-blocks without intermediate BF16 rounding.
        for (int kb = 0; kb < k_blocks; ++kb) {
            wait_lock(1);
            x_ping = !x_ping;
            const bfloat16* x = x_ping ? input_ping : input_pong;

            wait_lock(3);
            w_ping = !w_ping;
            const bfloat16* w = w_ping ? weight_ping : weight_pong;

            for (int k = 0; k < 256; ++k)
                acc = aie::mac(acc, aie::load_v<32>(w + k * 32), x[k]);

            give_lock(0);
            give_lock(2);
        }

        aie::store_v(accumulator, acc.to_vector<float>());
        wait_lock(4);
        y_ping = !y_ping;

        // Explicit round-to-nearest-even (RNE) to BF16 to match PyTorch linear numerics.
        auto* words = reinterpret_cast<unsigned short*>(y_ping ? output_ping : output_pong);
        for (int lane = 0; lane < 32; ++lane) {
            unsigned bits = *reinterpret_cast<unsigned*>(accumulator + lane);
            words[lane] = static_cast<unsigned short>((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
        }
        give_lock(5);
    }
}
