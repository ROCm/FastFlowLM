// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file verify/gdn_replay.cpp
/// \brief see gdn_replay.hpp
#include "gdn_replay.hpp"

#include <immintrin.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace q35v {
namespace {
constexpr int DK = 128, DV = 128, TS = DK + 2, AB = 3 * TS, CNT = DK * DV;

inline float bf(uint16_t v) { uint32_t u = (uint32_t)v << 16; float f; std::memcpy(&f, &u, 4); return f; }

// S = S0 folded over n tokens of arena blocks; u is DV floats of scratch
void fold_head(float* __restrict S, const float* __restrict S0, const uint16_t* __restrict blk0, int n, float* __restrict u) {
    alignas(64) float w[DV];
    for (int j = 0; j < DV; j++) u[j] = 0.f;
    for (int i = 0; i < DK; i++) {
        const float kk = bf(blk0[i]);
        const float* R = S0 + (size_t)i * DV;
        float* Sr = S + (size_t)i * DV;
        for (int j = 0; j < DV; j++) { const float x = R[j]; Sr[j] = x; u[j] += x * kk; }
    }
    for (int t = 0; t < n; t++) {
        const uint16_t* blk = blk0 + (size_t)t * AB;
        const uint16_t* vv = blk + TS;
        float alpha, beta;
        std::memcpy(&alpha, blk + DK, 4);
        std::memcpy(&beta, vv + DV, 4);
        for (int j = 0; j < DV; j++) u[j] = beta * (bf(vv[j]) - alpha * u[j]);
        if (t + 1 < n) {
            const uint16_t* nb = blk + AB;
            for (int j = 0; j < DV; j++) w[j] = 0.f;
            for (int i = 0; i < DK; i++) {
                const float kk = bf(blk[i]), kn = bf(nb[i]);
                float* Sr = S + (size_t)i * DV;
                for (int j = 0; j < DV; j++) { const float x = alpha * Sr[j] + kk * u[j]; Sr[j] = x; w[j] += x * kn; }
            }
            for (int j = 0; j < DV; j++) u[j] = w[j];
        } else {
            for (int i = 0; i < DK; i++) {
                const float kk = bf(blk[i]);
                float* Sr = S + (size_t)i * DV;
                for (int j = 0; j < DV; j++) Sr[j] = alpha * Sr[j] + kk * u[j];
            }
        }
    }
}

// the folded head goes back with streaming stores: it is read next by the device, not the host
void nt_store(float* dst, const float* src) {
    for (int i = 0; i < CNT; i += 16) _mm512_stream_ps(dst + i, _mm512_load_ps(src + i));
}

struct scratch {
    float* p = nullptr;
    scratch() {
#if defined(_WIN32)
        p = static_cast<float*>(_aligned_malloc((CNT + DV) * sizeof(float), 64));
#else
        p = static_cast<float*>(std::aligned_alloc(64, (CNT + DV) * sizeof(float)));
#endif
    }
    ~scratch() {
#if defined(_WIN32)
        _aligned_free(p);
#else
        std::free(p);
#endif
    }
};
} // namespace

void gdn_replay(const gdn_layout& t, const std::vector<gdn_replay_layer>& layers, int n) {
    if (n < 1 || n > t.L) throw std::runtime_error("q35v::gdn_replay: n out of range");
    if (t.head_dim != DK || t.arena_block != AB) throw std::runtime_error("q35v::gdn_replay: layout is not the 128-dim arena");
    const int H = t.v_heads;
    const int items = (int)layers.size() * (H + 1);
#pragma omp parallel
    {
        static thread_local scratch scr;
#pragma omp for schedule(dynamic, 1)
        for (int it = 0; it < items; it++) {
            const gdn_replay_layer& ly = layers[it / (H + 1)];
            const int h = it % (H + 1);
            if (h == H) {
                std::memmove(ly.kv, ly.aux + t.conv_out_offset + t.conv_out_at(n), t.conv_words * sizeof(bf16));
                continue;
            }
            const uint16_t* stage = reinterpret_cast<const uint16_t*>(ly.aux + t.arena_offset + t.arena_at(h, 0));
            float* S = reinterpret_cast<float*>(ly.kv + t.s_offset) + (size_t)h * CNT;
            fold_head(scr.p, S, stage, n, scr.p + CNT);
            nt_store(S, scr.p);
        }
    }
    _mm_sfence();
}

} // namespace q35v
