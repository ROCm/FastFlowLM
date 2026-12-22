// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file bonsai27b_host.hpp
/// \brief Host AVX2/AVX-512 + OpenMP kernels for Ternary Bonsai 2.5 27B embedding and block prefill.
#pragma once

#include <cstddef>
#include <cstdint>

namespace bonsai27b {

constexpr size_t kHidden = 5120;
constexpr size_t kFF = 17408;
constexpr size_t kOutK = 6144;
constexpr size_t kVocab = 248320;
constexpr size_t kRealVocab = 248077;
constexpr size_t kNumLayers = 64;
constexpr size_t kBlockT = 256;
constexpr size_t kHadBlock = 1024;
constexpr size_t kPq2RowBytes = (kHidden / 128) * 34;  // 1360 B

/// Dequantize one PQ2_0 embedding row (5120 values) and un-rotate: hidden_signs * H_1024(x) / 32.
void embed_pq2_row(const uint8_t* pq2_row, const float* hidden_signs, float* out_f32);

/// RMSNorm across T rows of width d: out[t] = x[t] / sqrt(mean(x[t]^2) + eps) * w.
void rmsnorm_rows(const float* x, size_t T, size_t d, const float* w, double eps, float* out);

/// Split token-major GEMM output y [T, N] into contiguous sub-matrices.
struct SplitPart {
    float* dst = nullptr;
    size_t off = 0;
    size_t width = 0;
};
void split_rows(const float* y, size_t T, size_t N, const SplitPart* parts, size_t n_parts);

/// Block-1024 Hadamard + bfp16ebs8 128-k x 32-token activation tiling for prefill_mm.xclbin.
void hadamard_tile_x_bfp(const float* x, size_t T, size_t K, const float* signs, uint8_t* out);

/// Fused SwiGLU (silu(g) * u) + block-1024 Hadamard + bfp16ebs8 tiling for down_proj.
void hadamard_tile_swiglu_bfp(const float* ug, size_t T, size_t ff, size_t ld, uint8_t* out);

/// Linear-attention Gated DeltaNet block recurrence (48 value heads, 16 key heads, head_dim=128).
/// Uses 8-plane Hadamard-space alpha/beta GEMM outputs when ab != nullptr.
void deltanet_block(size_t T, size_t t_real,
                    const float* qkv, const float* z, const float* ab, size_t ab_ld,
                    const float* convw, const float* ssm_a, const float* dt_bias, const float* ssm_nw,
                    uint16_t* conv_state_bf16, float* s_state_f32, float* og_out);

/// Full-attention Q/K RMSNorm + partial RoPE (rot=64, theta=1e7) + KV cache update (bf16).
/// Writes scaled Q (1/sqrt(256)) to Q_out [T, 6144] and bf16 [K|V] to kv_bf16 rows [pos0, pos0 + t_real).
void attention_prep(size_t T, size_t t_real, size_t pos0,
                    const float* q, const float* k, const float* v,
                    const float* qn, const float* kn, const double* inv_freq,
                    uint16_t* kv_bf16, float* Q_out);

/// Pack scaled Q [T=256, 24*256] into prefill_attn.xclbin fa_q BO ([24][320][256] bf16, log2(e) scaled).
void pack_fa256_q(const float* Q, size_t pos0, uint16_t* fa_q_out);

/// Apply sigmoid(gate) to attention output o [T=256, 6144] -> og [T=256, 6144] (zero past t_real).
void apply_attn_gate(const float* o, const float* gate, size_t T, size_t t_real, float* og_out);

/// Convert float32 array to IEEE bf16 (round-to-nearest-even).
void f32_to_bf16_vec(const float* src, uint16_t* dst, size_t n);

}  // namespace bonsai27b
