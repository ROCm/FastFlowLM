// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file qwen4_moe_ops.hpp
/// \brief Host C++20/OpenMP reference implementations of Qwen4-35B-A3B building blocks:
///        1. Grouped RMSNorm with (1 + weight) convention (qwen4_rms_norm_1plus)
///           and Gated RMSNorm with SiLU (qwen4_rms_norm_gated)
///        2. 4-stream Gated Residual / Hyper-Connections (gated_residual_mix / gated_residual_inject)
///        3. Hashed N-gram lookup + zero-copy mmap table (NgramHasher / MappedNgramTable)
///        4. PLE layer with dilated causal depthwise conv1d + recurrent state (ple_layer_forward)
///        5. QSA Indexer 4-token key compression + causal top-k selection (qsa_indexer_forward)
///        6. Gated DeltaNet linear attention (gated_deltanet_step / gated_deltanet_prefill)
///        7. QSA Full Attention with partial RoPE + output gate (qsa_attention_step / qsa_attention_prefill)
///        8. Sparse MoE block with routed + sigmoid-gated shared expert (moe_block_forward)
///        9. Compact Q4NX/BF16/F32 weight representation + on-the-fly dequantized linear ops
#pragma once

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif
#include "tensor_utils/mapped_file.hpp"

namespace qwen4_cpu {

// ---------------------------------------------------------------------------
// Scalar conversion & activation helpers
// ---------------------------------------------------------------------------

inline float bf16_bits_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline uint16_t f32_to_bf16_bits(float v) {
    uint32_t u;
    std::memcpy(&u, &v, sizeof(u));
    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

inline float fp16_bits_to_f32(uint16_t h) {
    uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            int exp_i = 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                --exp_i;
            }
            mant &= 0x03FFu;
            bits = sign | (static_cast<uint32_t>(exp_i + 112) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

inline float sigmoid_f32(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

inline float silu_f32(float x) {
    return x * sigmoid_f32(x);
}

inline float softplus_f32(float x) {
    if (x > 20.0f) return x;
    if (x < -20.0f) return std::exp(x);
    return std::log1p(std::exp(x));
}

inline int8_t sign_extend_i4(uint8_t nibble) {
    return static_cast<int8_t>(static_cast<int8_t>(nibble << 4) >> 4);
}

// ---------------------------------------------------------------------------
// Generic Quantized / Plain Linear Weight representation (Q4_K / Q8_0 / Q4_0 / Q4_1 / BF16 / F32 / FP16)
// ---------------------------------------------------------------------------

enum class WeightFormat : uint8_t {
    NONE = 0,
    BF16,
    F32,
    FP16,
    Q4_K,   // FLM Q4_K 32x256 chunk = 4736 B
    Q8_0,   // FLM Q8NX 32x256 chunk = 8704 B
    Q4_0,   // FLM Q4_0 32x256 chunk = 4608 B
    Q4_1    // FLM Q4_1 32x256 chunk = 5120 B
};

static constexpr int Q4NX_ROW_BLK = 32;
static constexpr int Q4NX_COL_BLK = 256;
static constexpr int Q4NX_GRP_SIZE = 32;
static constexpr size_t Q4K_BLK_BYTES = 4736;
static constexpr size_t Q80_BLK_BYTES = 8704;
static constexpr size_t Q40_BLK_BYTES = 4608;
static constexpr size_t Q41_BLK_BYTES = 5120;

inline size_t quant_block_bytes(WeightFormat fmt) {
    switch (fmt) {
        case WeightFormat::Q4_K: return Q4K_BLK_BYTES;
        case WeightFormat::Q8_0: return Q80_BLK_BYTES;
        case WeightFormat::Q4_0: return Q40_BLK_BYTES;
        case WeightFormat::Q4_1: return Q41_BLK_BYTES;
        default: return 0;
    }
}

inline bool is_packed_quant(WeightFormat fmt) {
    return fmt == WeightFormat::Q4_K || fmt == WeightFormat::Q8_0 ||
           fmt == WeightFormat::Q4_0 || fmt == WeightFormat::Q4_1;
}

/// Non-owning view over a [rows, cols] linear weight matrix.
struct QuantLinearView {
    WeightFormat format = WeightFormat::NONE;
    int rows = 0;         // logical output features (out_dim)
    int cols = 0;         // logical input features (in_dim)
    int cols_padded = 0;  // padded cols for packed block formats (multiple of 256)
    const uint8_t* data = nullptr;

    bool valid() const { return format != WeightFormat::NONE && data != nullptr && rows > 0 && cols > 0; }
};

/// Owning storage for a [rows, cols] linear weight matrix (or stacked [num_experts * rows, cols]).
struct QuantLinearWeight {
    WeightFormat format = WeightFormat::NONE;
    int rows = 0;
    int cols = 0;
    int cols_padded = 0;
    std::vector<uint8_t> raw;

    bool valid() const { return format != WeightFormat::NONE && !raw.empty() && rows > 0 && cols > 0; }

    QuantLinearView view() const {
        return QuantLinearView{format, rows, cols, cols_padded, raw.data()};
    }

    /// Zero-copy row slice [row_offset, row_offset + num_rows).
    /// For packed block formats, row_offset must be a multiple of 32.
    QuantLinearView slice_rows(int row_offset, int num_rows) const {
        assert(row_offset >= 0 && num_rows >= 0 && row_offset + num_rows <= rows);
        if (!valid() || num_rows == 0) return {};
        size_t byte_off = 0;
        switch (format) {
            case WeightFormat::BF16:
            case WeightFormat::FP16:
                byte_off = static_cast<size_t>(row_offset) * cols * 2;
                break;
            case WeightFormat::F32:
                byte_off = static_cast<size_t>(row_offset) * cols * 4;
                break;
            case WeightFormat::Q4_K:
            case WeightFormat::Q8_0:
            case WeightFormat::Q4_0:
            case WeightFormat::Q4_1: {
                assert(row_offset % Q4NX_ROW_BLK == 0);
                int col_blocks = cols_padded / Q4NX_COL_BLK;
                byte_off = static_cast<size_t>(row_offset / Q4NX_ROW_BLK) * col_blocks * quant_block_bytes(format);
                break;
            }
            default:
                return {};
        }
        return QuantLinearView{format, num_rows, cols, cols_padded, raw.data() + byte_off};
    }

    static QuantLinearWeight from_f32(const float* src, int r, int c) {
        QuantLinearWeight w;
        w.format = WeightFormat::F32;
        w.rows = r;
        w.cols = c;
        w.cols_padded = c;
        w.raw.resize(static_cast<size_t>(r) * c * sizeof(float));
        std::memcpy(w.raw.data(), src, w.raw.size());
        return w;
    }

    static QuantLinearWeight from_bf16(const uint16_t* src, int r, int c) {
        QuantLinearWeight w;
        w.format = WeightFormat::BF16;
        w.rows = r;
        w.cols = c;
        w.cols_padded = c;
        w.raw.resize(static_cast<size_t>(r) * c * sizeof(uint16_t));
        std::memcpy(w.raw.data(), src, w.raw.size());
        return w;
    }
};

/// Plain row-major FP32 linear: y[t, out_dim] = sum_k x[t, k] * w[out_dim, k]
inline void linear_f32(
    float* y,
    const float* x,
    const float* w,
    int seq_len,
    int in_dim,
    int out_dim
) {
    #pragma omp parallel for schedule(static) if (seq_len * out_dim >= 4096)
    for (int t = 0; t < seq_len; ++t) {
        const float* xt = x + static_cast<size_t>(t) * in_dim;
        float* yt = y + static_cast<size_t>(t) * out_dim;
        for (int o = 0; o < out_dim; ++o) {
            const float* wo = w + static_cast<size_t>(o) * in_dim;
            float acc = 0.0f;
            for (int k = 0; k < in_dim; ++k) {
                acc += xt[k] * wo[k];
            }
            yt[o] = acc;
        }
    }
}

/// On-the-fly dequantized linear forward:
///   x: [seq_len, w.cols] float32
///   y: [seq_len, w.rows] float32
inline void linear_quant_f32(
    float* y,
    const float* x,
    const QuantLinearView& w,
    int seq_len
) {
    const int out_dim = w.rows;
    const int in_dim = w.cols;
    if (seq_len <= 0 || out_dim <= 0 || in_dim <= 0) return;

    if (w.format == WeightFormat::F32) {
        const float* wf = reinterpret_cast<const float*>(w.data);
        if (seq_len == 1) {
            #pragma omp parallel for schedule(static) if (out_dim >= 256)
            for (int o = 0; o < out_dim; ++o) {
                const float* wo = wf + static_cast<size_t>(o) * in_dim;
                float acc = 0.0f;
                for (int k = 0; k < in_dim; ++k) acc += x[k] * wo[k];
                y[o] = acc;
            }
        } else {
            linear_f32(y, x, wf, seq_len, in_dim, out_dim);
        }
        return;
    }

    if (w.format == WeightFormat::BF16) {
        const uint16_t* wb = reinterpret_cast<const uint16_t*>(w.data);
        if (seq_len == 1) {
            #pragma omp parallel for schedule(static) if (out_dim >= 256)
            for (int o = 0; o < out_dim; ++o) {
                const uint16_t* wo = wb + static_cast<size_t>(o) * in_dim;
                float acc = 0.0f;
                for (int k = 0; k < in_dim; ++k) {
                    acc += x[k] * bf16_bits_to_f32(wo[k]);
                }
                y[o] = acc;
            }
        } else {
            #pragma omp parallel for schedule(static) collapse(2) if (static_cast<int64_t>(seq_len) * out_dim >= 4096)
            for (int t = 0; t < seq_len; ++t) {
                for (int o = 0; o < out_dim; ++o) {
                    const float* xt = x + static_cast<size_t>(t) * in_dim;
                    const uint16_t* wo = wb + static_cast<size_t>(o) * in_dim;
                    float acc = 0.0f;
                    for (int k = 0; k < in_dim; ++k) {
                        acc += xt[k] * bf16_bits_to_f32(wo[k]);
                    }
                    y[static_cast<size_t>(t) * out_dim + o] = acc;
                }
            }
        }
        return;
    }

    if (w.format == WeightFormat::FP16) {
        const uint16_t* wh = reinterpret_cast<const uint16_t*>(w.data);
        #pragma omp parallel for schedule(static) collapse(2) if (static_cast<int64_t>(seq_len) * out_dim >= 4096)
        for (int t = 0; t < seq_len; ++t) {
            for (int o = 0; o < out_dim; ++o) {
                const float* xt = x + static_cast<size_t>(t) * in_dim;
                const uint16_t* wo = wh + static_cast<size_t>(o) * in_dim;
                float acc = 0.0f;
                for (int k = 0; k < in_dim; ++k) {
                    acc += xt[k] * fp16_bits_to_f32(wo[k]);
                }
                y[static_cast<size_t>(t) * out_dim + o] = acc;
            }
        }
        return;
    }

    // Packed block formats: 32 x 256 chunks in row-major block order
    const int row_blocks = (out_dim + Q4NX_ROW_BLK - 1) / Q4NX_ROW_BLK;
    const int col_blocks = w.cols_padded / Q4NX_COL_BLK;
    const size_t blk_bytes = quant_block_bytes(w.format);

    #pragma omp parallel for schedule(static) collapse(2) if (static_cast<int64_t>(seq_len) * row_blocks >= 8)
    for (int t = 0; t < seq_len; ++t) {
        for (int rb = 0; rb < row_blocks; ++rb) {
            const float* xt = x + static_cast<size_t>(t) * in_dim;
            float* yt = y + static_cast<size_t>(t) * out_dim;
            const int r_base = rb * Q4NX_ROW_BLK;
            const int r_count = std::min(Q4NX_ROW_BLK, out_dim - r_base);

            float acc[Q4NX_ROW_BLK];
            std::memset(acc, 0, sizeof(acc));

            for (int cb = 0; cb < col_blocks; ++cb) {
                const uint8_t* blk = w.data + (static_cast<size_t>(rb) * col_blocks + cb) * blk_bytes;
                const int c_base = cb * Q4NX_COL_BLK;
                const int c_valid = std::max(0, std::min(Q4NX_COL_BLK, in_dim - c_base));
                if (c_valid == 0) continue;

                if (w.format == WeightFormat::Q4_K) {
                    const uint8_t* s8 = blk;
                    const uint8_t* m8 = blk + 256;
                    const uint8_t* qs = blk + 512;
                    const uint16_t* S_u16 = reinterpret_cast<const uint16_t*>(blk + 4608);
                    const uint16_t* M_u16 = reinterpret_cast<const uint16_t*>(blk + 4672);

                    float S_f[Q4NX_ROW_BLK];
                    float M_f[Q4NX_ROW_BLK];
                    for (int r = 0; r < Q4NX_ROW_BLK; ++r) {
                        S_f[r] = bf16_bits_to_f32(S_u16[r]);
                        M_f[r] = bf16_bits_to_f32(M_u16[r]);
                    }

                    for (int g = 0; g < 8; ++g) {
                        const int gc_start = g * Q4NX_GRP_SIZE;
                        const int gc_end = std::min(gc_start + Q4NX_GRP_SIZE, c_valid);
                        if (gc_start >= gc_end) break;

                        float qacc[Q4NX_ROW_BLK];
                        std::memset(qacc, 0, sizeof(qacc));
                        float x_sum = 0.0f;

                        for (int c = gc_start; c < gc_end; ++c) {
                            const float xc = xt[c_base + c];
                            x_sum += xc;
                            const uint8_t* qcol = qs + static_cast<size_t>(c) * 16;
                            for (int b = 0; b < 16; ++b) {
                                uint8_t byte = qcol[b];
                                qacc[2 * b]     += xc * static_cast<float>(byte & 0x0Fu);
                                qacc[2 * b + 1] += xc * static_cast<float>(byte >> 4);
                            }
                        }

                        const uint8_t* sg = s8 + g * Q4NX_ROW_BLK;
                        const uint8_t* mg = m8 + g * Q4NX_ROW_BLK;
                        for (int r = 0; r < r_count; ++r) {
                            const float eff_s = S_f[r] * static_cast<float>(sg[r]);
                            const float eff_m = M_f[r] * static_cast<float>(mg[r]);
                            acc[r] += eff_s * qacc[r] + eff_m * x_sum;
                        }
                    }
                } else if (w.format == WeightFormat::Q8_0) {
                    const uint16_t* sc_u16 = reinterpret_cast<const uint16_t*>(blk);
                    const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 512);

                    for (int g = 0; g < 8; ++g) {
                        const int gc_start = g * Q4NX_GRP_SIZE;
                        const int gc_end = std::min(gc_start + Q4NX_GRP_SIZE, c_valid);
                        if (gc_start >= gc_end) break;

                        float qacc[Q4NX_ROW_BLK];
                        std::memset(qacc, 0, sizeof(qacc));
                        for (int c = gc_start; c < gc_end; ++c) {
                            const float xc = xt[c_base + c];
                            const int8_t* qcol = qs + static_cast<size_t>(c) * Q4NX_ROW_BLK;
                            for (int r = 0; r < r_count; ++r) {
                                qacc[r] += xc * static_cast<float>(qcol[r]);
                            }
                        }

                        const uint16_t* scg = sc_u16 + g * Q4NX_ROW_BLK;
                        for (int r = 0; r < r_count; ++r) {
                            acc[r] += bf16_bits_to_f32(scg[r]) * qacc[r];
                        }
                    }
                } else if (w.format == WeightFormat::Q4_0) {
                    const uint16_t* sc_u16 = reinterpret_cast<const uint16_t*>(blk);
                    const uint8_t* qs = blk + 512;

                    for (int g = 0; g < 8; ++g) {
                        const int gc_start = g * Q4NX_GRP_SIZE;
                        const int gc_end = std::min(gc_start + Q4NX_GRP_SIZE, c_valid);
                        if (gc_start >= gc_end) break;

                        float qacc[Q4NX_ROW_BLK];
                        std::memset(qacc, 0, sizeof(qacc));
                        for (int c = gc_start; c < gc_end; ++c) {
                            const float xc = xt[c_base + c];
                            const uint8_t* qcol = qs + static_cast<size_t>(c) * 16;
                            for (int b = 0; b < 16; ++b) {
                                uint8_t byte = qcol[b];
                                qacc[2 * b]     += xc * static_cast<float>(sign_extend_i4(byte & 0x0Fu));
                                qacc[2 * b + 1] += xc * static_cast<float>(sign_extend_i4(byte >> 4));
                            }
                        }

                        const uint16_t* scg = sc_u16 + g * Q4NX_ROW_BLK;
                        for (int r = 0; r < r_count; ++r) {
                            acc[r] += bf16_bits_to_f32(scg[r]) * qacc[r];
                        }
                    }
                } else if (w.format == WeightFormat::Q4_1) {
                    const uint16_t* sc_u16 = reinterpret_cast<const uint16_t*>(blk);
                    const uint16_t* mn_u16 = reinterpret_cast<const uint16_t*>(blk + 512);
                    const uint8_t* qs = blk + 1024;

                    for (int g = 0; g < 8; ++g) {
                        const int gc_start = g * Q4NX_GRP_SIZE;
                        const int gc_end = std::min(gc_start + Q4NX_GRP_SIZE, c_valid);
                        if (gc_start >= gc_end) break;

                        float qacc[Q4NX_ROW_BLK];
                        std::memset(qacc, 0, sizeof(qacc));
                        float x_sum = 0.0f;
                        for (int c = gc_start; c < gc_end; ++c) {
                            const float xc = xt[c_base + c];
                            x_sum += xc;
                            const uint8_t* qcol = qs + static_cast<size_t>(c) * 16;
                            for (int b = 0; b < 16; ++b) {
                                uint8_t byte = qcol[b];
                                qacc[2 * b]     += xc * static_cast<float>(byte & 0x0Fu);
                                qacc[2 * b + 1] += xc * static_cast<float>(byte >> 4);
                            }
                        }

                        const uint16_t* scg = sc_u16 + g * Q4NX_ROW_BLK;
                        const uint16_t* mng = mn_u16 + g * Q4NX_ROW_BLK;
                        for (int r = 0; r < r_count; ++r) {
                            acc[r] += bf16_bits_to_f32(scg[r]) * qacc[r] + bf16_bits_to_f32(mng[r]) * x_sum;
                        }
                    }
                }
            }

            for (int r = 0; r < r_count; ++r) {
                yt[r_base + r] = acc[r];
            }
        }
    }
}

/// Dequantize a QuantLinearView into dense row-major FP32 [w.rows, w.cols].
inline void dequantize_to_f32(const QuantLinearView& w, float* dst) {
    const int out_dim = w.rows;
    const int in_dim = w.cols;
    if (w.format == WeightFormat::F32) {
        std::memcpy(dst, w.data, static_cast<size_t>(out_dim) * in_dim * sizeof(float));
        return;
    }
    if (w.format == WeightFormat::BF16) {
        const uint16_t* src = reinterpret_cast<const uint16_t*>(w.data);
        for (size_t i = 0; i < static_cast<size_t>(out_dim) * in_dim; ++i) {
            dst[i] = bf16_bits_to_f32(src[i]);
        }
        return;
    }
    if (w.format == WeightFormat::FP16) {
        const uint16_t* src = reinterpret_cast<const uint16_t*>(w.data);
        for (size_t i = 0; i < static_cast<size_t>(out_dim) * in_dim; ++i) {
            dst[i] = fp16_bits_to_f32(src[i]);
        }
        return;
    }

    const int row_blocks = (out_dim + Q4NX_ROW_BLK - 1) / Q4NX_ROW_BLK;
    const int col_blocks = w.cols_padded / Q4NX_COL_BLK;
    const size_t blk_bytes = quant_block_bytes(w.format);

    for (int rb = 0; rb < row_blocks; ++rb) {
        const int r_base = rb * Q4NX_ROW_BLK;
        const int r_count = std::min(Q4NX_ROW_BLK, out_dim - r_base);
        for (int cb = 0; cb < col_blocks; ++cb) {
            const uint8_t* blk = w.data + (static_cast<size_t>(rb) * col_blocks + cb) * blk_bytes;
            const int c_base = cb * Q4NX_COL_BLK;
            const int c_valid = std::max(0, std::min(Q4NX_COL_BLK, in_dim - c_base));
            for (int c = 0; c < c_valid; ++c) {
                const int g = c / Q4NX_GRP_SIZE;
                for (int r = 0; r < r_count; ++r) {
                    float val = 0.0f;
                    if (w.format == WeightFormat::Q4_K) {
                        const uint8_t* s8 = blk;
                        const uint8_t* m8 = blk + 256;
                        const uint8_t* qs = blk + 512;
                        const uint16_t* S_u16 = reinterpret_cast<const uint16_t*>(blk + 4608);
                        const uint16_t* M_u16 = reinterpret_cast<const uint16_t*>(blk + 4672);
                        uint8_t byte = qs[c * 16 + (r >> 1)];
                        uint8_t q = (r & 1) ? (byte >> 4) : (byte & 0x0Fu);
                        val = (bf16_bits_to_f32(S_u16[r]) * static_cast<float>(s8[g * 32 + r])) * static_cast<float>(q) +
                              (bf16_bits_to_f32(M_u16[r]) * static_cast<float>(m8[g * 32 + r]));
                    } else if (w.format == WeightFormat::Q8_0) {
                        const uint16_t* sc = reinterpret_cast<const uint16_t*>(blk);
                        const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 512);
                        val = bf16_bits_to_f32(sc[g * 32 + r]) * static_cast<float>(qs[c * 32 + r]);
                    } else if (w.format == WeightFormat::Q4_0) {
                        const uint16_t* sc = reinterpret_cast<const uint16_t*>(blk);
                        const uint8_t* qs = blk + 512;
                        uint8_t byte = qs[c * 16 + (r >> 1)];
                        int8_t q = sign_extend_i4((r & 1) ? (byte >> 4) : (byte & 0x0Fu));
                        val = bf16_bits_to_f32(sc[g * 32 + r]) * static_cast<float>(q);
                    } else if (w.format == WeightFormat::Q4_1) {
                        const uint16_t* sc = reinterpret_cast<const uint16_t*>(blk);
                        const uint16_t* mn = reinterpret_cast<const uint16_t*>(blk + 512);
                        const uint8_t* qs = blk + 1024;
                        uint8_t byte = qs[c * 16 + (r >> 1)];
                        uint8_t q = (r & 1) ? (byte >> 4) : (byte & 0x0Fu);
                        val = bf16_bits_to_f32(sc[g * 32 + r]) * static_cast<float>(q) + bf16_bits_to_f32(mn[g * 32 + r]);
                    }
                    dst[static_cast<size_t>(r_base + r) * in_dim + c_base + c] = val;
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 1. RMSNorm (1 + weight) & Gated RMSNorm (SiLU)
// ---------------------------------------------------------------------------

/// Grouped RMSNorm with Qwen4's (1.0 + weight) scaling convention.
/// x, out: [seq_len, hidden_size]; weight: [hidden_size] (or [group_size] if per_group_shared_weight).
/// Normalizes independently per chunk of `group_size` elements.
inline void qwen4_rms_norm_1plus(
    float* out,
    const float* x,
    const float* weight,
    int seq_len,
    int hidden_size,
    int group_size,
    float eps = 1e-6f,
    bool weight_per_group_shared = false
) {
    const int num_groups = hidden_size / group_size;
    #pragma omp parallel for schedule(static) if (seq_len * num_groups >= 64)
    for (int t = 0; t < seq_len; ++t) {
        const float* xt = x + static_cast<size_t>(t) * hidden_size;
        float* ot = out + static_cast<size_t>(t) * hidden_size;
        for (int g = 0; g < num_groups; ++g) {
            const int base = g * group_size;
            const float* wg = weight_per_group_shared ? weight : (weight + base);
            double sum_sq = 0.0;
            for (int i = 0; i < group_size; ++i) {
                double v = xt[base + i];
                sum_sq += v * v;
            }
            const float inv_rms = 1.0f / std::sqrt(static_cast<float>(sum_sq / group_size) + eps);
            for (int i = 0; i < group_size; ++i) {
                ot[base + i] = xt[base + i] * inv_rms * (1.0f + wg[i]);
            }
        }
    }
}

/// Alias kept for backwards compatibility with existing callers/tests.
inline void rms_norm_1plus(
    float* out,
    const float* x,
    const float* weight,
    int seq_len,
    int hidden_size,
    int group_size,
    float eps = 1e-6f
) {
    qwen4_rms_norm_1plus(out, x, weight, seq_len, hidden_size, group_size, eps, false);
}

/// Qwen4MoeTextRMSNormGated (used in GatedDeltaNet output norm):
///   out[r, i] = (x[r, i] / sqrt(mean(x[r]^2) + eps)) * weight[i] * act(gate[r, i])
/// where act is sigmoid (Qwen4 default, output_gate_type="sigmoid") or silu (output_gate_type="silu").
/// Note: weight is multiplied directly (NOT 1 + weight), matching HF Qwen4MoeTextRMSNormGated.
inline void qwen4_rms_norm_gated(
    float* out,
    const float* x,
    const float* gate,
    const float* weight,
    int num_rows,
    int dim,
    float eps = 1e-6f,
    bool use_sigmoid_gate = true
) {
    #pragma omp parallel for schedule(static) if (num_rows >= 64)
    for (int r = 0; r < num_rows; ++r) {
        const float* xr = x + static_cast<size_t>(r) * dim;
        const float* gr = gate + static_cast<size_t>(r) * dim;
        float* otr = out + static_cast<size_t>(r) * dim;
        double sum_sq = 0.0;
        for (int i = 0; i < dim; ++i) {
            double v = xr[i];
            sum_sq += v * v;
        }
        const float inv_rms = 1.0f / std::sqrt(static_cast<float>(sum_sq / dim) + eps);
        if (use_sigmoid_gate) {
            for (int i = 0; i < dim; ++i) {
                otr[i] = xr[i] * inv_rms * weight[i] * sigmoid_f32(gr[i]);
            }
        } else {
            for (int i = 0; i < dim; ++i) {
                otr[i] = xr[i] * inv_rms * weight[i] * silu_f32(gr[i]);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Qwen4MoeTextGatedResidual (4-stream Hyper-Connections)
// ---------------------------------------------------------------------------

/// Qwen4MoeTextGatedResidual (Hyper-Connection pre-block mixer + injection weights).
/// hyper_input: [seq_len, hc_count * hidden_size]
/// mixed_out:   [seq_len, hidden_size]
/// inject_out:  [seq_len, hc_count] (nullptr when use_combine == false, i.e. final mixer)
inline void gated_residual_mix(
    float* mixed_out,
    float* inject_out,
    const float* hyper_input,
    const float* hc_norm_w,
    const float* down_w,    // [hc_lowrank, hc_hidden]
    const float* up_w,      // [hc_hidden, hc_lowrank]
    const float* inject_w,  // [hc_count, hc_hidden] or nullptr
    int seq_len,
    int hidden_size,
    int hc_count,
    int hc_lowrank,
    float eps = 1e-6f
) {
    const int hc_hidden = hc_count * hidden_size;
    std::vector<float> normed(static_cast<size_t>(seq_len) * hc_hidden);
    std::vector<float> low(static_cast<size_t>(seq_len) * hc_lowrank);
    std::vector<float> up(static_cast<size_t>(seq_len) * hc_hidden);

    qwen4_rms_norm_1plus(normed.data(), hyper_input, hc_norm_w, seq_len, hc_hidden, hidden_size, eps);

    linear_f32(low.data(), normed.data(), down_w, seq_len, hc_hidden, hc_lowrank);
    const float inv_hc = 1.0f / static_cast<float>(hc_count);
    for (float& v : low) {
        v = silu_f32(v * inv_hc);
    }

    linear_f32(up.data(), low.data(), up_w, seq_len, hc_lowrank, hc_hidden);

    #pragma omp parallel for schedule(static) if (seq_len >= 4)
    for (int t = 0; t < seq_len; ++t) {
        const float* nt = normed.data() + static_cast<size_t>(t) * hc_hidden;
        const float* ut = up.data() + static_cast<size_t>(t) * hc_hidden;
        float* mt = mixed_out + static_cast<size_t>(t) * hidden_size;
        std::fill(mt, mt + hidden_size, 0.0f);
        for (int c = 0; c < hc_count; ++c) {
            const float* nc = nt + static_cast<size_t>(c) * hidden_size;
            const float* uc = ut + static_cast<size_t>(c) * hidden_size;
            for (int d = 0; d < hidden_size; ++d) {
                mt[d] += sigmoid_f32(uc[d]) * nc[d];
            }
        }
        for (int d = 0; d < hidden_size; ++d) {
            mt[d] *= inv_hc;
        }
    }

    if (inject_w && inject_out) {
        linear_f32(inject_out, normed.data(), inject_w, seq_len, hc_hidden, hc_count);
        for (int i = 0; i < seq_len * hc_count; ++i) {
            inject_out[i] = 2.0f * sigmoid_f32(inject_out[i] * inv_hc);
        }
    }
}

/// Inject a single-stream block output back into all `hc_count` hyper-connection streams:
/// hyper_inout[t, c, d] += block_out[t, d] * inject_weights[t, c]
inline void gated_residual_inject(
    float* hyper_inout,
    const float* block_out,
    const float* inject_weights,
    int seq_len,
    int hidden_size,
    int hc_count
) {
    const int hc_hidden = hc_count * hidden_size;
    #pragma omp parallel for schedule(static) if (seq_len >= 4)
    for (int t = 0; t < seq_len; ++t) {
        float* ht = hyper_inout + static_cast<size_t>(t) * hc_hidden;
        const float* bt = block_out + static_cast<size_t>(t) * hidden_size;
        const float* wt = inject_weights + static_cast<size_t>(t) * hc_count;
        for (int c = 0; c < hc_count; ++c) {
            const float scale = wt[c];
            float* hc = ht + static_cast<size_t>(c) * hidden_size;
            for (int d = 0; d < hidden_size; ++d) {
                hc[d] += bt[d] * scale;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 3. Qwen4MoeTextNGramEmbedding hashing & zero-copy MappedNgramTable
// ---------------------------------------------------------------------------

struct NgramHasher {
    static constexpr uint64_t SPLITMIX_GAMMA = 0x9E3779B97F4A7C15ULL;
    static constexpr uint64_t SPLITMIX_M1 = 0xBF58476D1CE4E5B9ULL;
    static constexpr uint64_t SPLITMIX_M2 = 0x94D049BB133111EBULL;
    static constexpr uint64_t PRIME_1 = 10007ULL;

    int ngram_size = 3;
    int heads_per_ngram = 8;
    int ngram_heads = 16;
    int64_t eos_token_id = 248044;
    std::vector<int64_t> layer_multipliers;
    std::vector<int64_t> head_vocab_sizes;
    std::vector<int64_t> head_offsets;
    int64_t total_vocab_size = 0;
    int64_t padded_vocab_size = 0;

    /// Exact match to HF `_splitmix64` in modeling_qwen4_moe.py:
    /// adds SPLITMIX_GAMMA before the Murmur/SplitMix64 finalizer steps.
    static uint64_t splitmix64(uint64_t value) {
        value += SPLITMIX_GAMMA;
        value = (value ^ (value >> 30)) * SPLITMIX_M1;
        value = (value ^ (value >> 27)) * SPLITMIX_M2;
        return value ^ (value >> 31);
    }

    static bool is_prime(int64_t v) {
        if (v < 2) return false;
        if (v % 2 == 0) return v == 2;
        for (int64_t d = 3; d * d <= v; d += 2) {
            if (v % d == 0) return false;
        }
        return true;
    }

    static int64_t find_nth_prime_after(int64_t start, int count) {
        int64_t p = start;
        for (int i = 0; i < count; ++i) {
            ++p;
            while (!is_prime(p)) ++p;
        }
        return p;
    }

    void init(
        int64_t unigram_vocab_size,
        int ngram_size_in = 3,
        int heads_per_ngram_in = 8,
        int64_t ngram_vocab_size_base = 10000000,
        int64_t vocab_divisor = 512,
        int ple_layer_index = 0,
        int64_t eos_id = 248044,
        uint64_t seed = 42
    ) {
        ngram_size = ngram_size_in;
        heads_per_ngram = heads_per_ngram_in;
        ngram_heads = (ngram_size - 1) * heads_per_ngram;
        eos_token_id = eos_id;

        const uint64_t max_long = (1ULL << 63) - 1ULL;
        const uint64_t mult_max = max_long / static_cast<uint64_t>(std::max<int64_t>(unigram_vocab_size, 1));
        const uint64_t half_bound = std::max<uint64_t>(1, mult_max / 2);
        const uint64_t base_seed = seed + PRIME_1 * static_cast<uint64_t>(ple_layer_index);

        layer_multipliers.resize(ngram_size);
        for (int idx = 0; idx < ngram_size; ++idx) {
            uint64_t val = base_seed + SPLITMIX_GAMMA * static_cast<uint64_t>(idx + 1);
            layer_multipliers[idx] = static_cast<int64_t>(2ULL * (splitmix64(val) % half_bound) + 1ULL);
        }

        head_vocab_sizes.clear();
        head_offsets.clear();
        total_vocab_size = 0;
        for (int h = 0; h < ngram_heads; ++h) {
            int global_h = ple_layer_index * ngram_heads + h;
            int64_t sz = find_nth_prime_after(ngram_vocab_size_base - 1, global_h + 1);
            head_vocab_sizes.push_back(sz);
            head_offsets.push_back(total_vocab_size);
            total_vocab_size += sz;
        }
        padded_vocab_size = ((total_vocab_size + vocab_divisor - 1) / vocab_divisor) * vocab_divisor;
    }

    /// Compute hashed n-gram table row IDs for `input_ids` given `prev_context`.
    /// Output shape: [input_ids.size(), ngram_heads].
    /// If `next_context` is non-null, writes the updated `ngram_size - 1` context tokens into it.
    void compute_ids(
        std::vector<int64_t>& out_ids,
        const std::vector<int64_t>& prev_context,
        const std::vector<int64_t>& input_ids,
        std::vector<int64_t>* next_context = nullptr
    ) const {
        const int ctx_len = ngram_size - 1;
        const int L = static_cast<int>(input_ids.size());
        std::vector<int64_t> hist(ctx_len + L, eos_token_id);
        const int copy_ctx = std::min(ctx_len, static_cast<int>(prev_context.size()));
        for (int i = 0; i < copy_ctx; ++i) {
            hist[ctx_len - copy_ctx + i] = prev_context[prev_context.size() - copy_ctx + i];
        }
        for (int i = 0; i < L; ++i) {
            hist[ctx_len + i] = input_ids[i];
        }

        if (next_context) {
            next_context->assign(hist.end() - ctx_len, hist.end());
        }

        const int H = static_cast<int>(hist.size());
        std::vector<int> seg_start(H, 0);
        int last_eos = -1;
        for (int i = 0; i < H; ++i) {
            seg_start[i] = last_eos + 1;
            if (hist[i] == eos_token_id) {
                last_eos = i;
            }
        }

        out_ids.resize(static_cast<size_t>(L) * ngram_heads);
        for (int t = 0; t < L; ++t) {
            const int pos = ctx_len + t;
            const int pos_in_seg = pos - seg_start[pos];
            auto shifted = [&](int shift) -> int64_t {
                if (shift == 0) return hist[pos];
                if (pos_in_seg >= shift && pos - shift >= 0) return hist[pos - shift];
                return eos_token_id;
            };

            for (int ngram = 2; ngram <= ngram_size; ++ngram) {
                int64_t mixed = shifted(0) * layer_multipliers[0];
                for (int p = 1; p < ngram; ++p) {
                    mixed ^= (shifted(p) * layer_multipliers[p]);
                }
                const int start_h = (ngram - 2) * heads_per_ngram;
                for (int h = 0; h < heads_per_ngram; ++h) {
                    const int64_t vs = head_vocab_sizes[start_h + h];
                    int64_t rem = mixed % vs;
                    if (rem < 0) rem += vs;  // Python/torch.remainder semantics
                    out_ids[static_cast<size_t>(t) * ngram_heads + start_h + h] = rem + head_offsets[start_h + h];
                }
            }
        }
    }
};

/// Zero-copy mmap table for `model.ple.ngram_embedding.weight`, supporting BF16, F32,
/// raw GGML Q8_0 rows (34 bytes per 32 elements: fp16 scale + 32 int8 quants), and
/// raw GGML Q5_0 rows (22 bytes per 32 elements: fp16 scale + uint32 qh + 16 nibble bytes),
/// with automatic fallback to an in-memory buffer for small test checkpoints.
class MappedNgramTable {
public:
    enum class RowFormat : uint8_t {
        NONE = 0,
        BF16,
        F32,
        GGML_Q8_0,
        GGML_Q5_0
    };

private:
    int64_t num_rows_ = 0;
    int head_dim_ = 0;
    size_t row_bytes_ = 0;
    RowFormat fmt_ = RowFormat::NONE;
    mapped_file mapped_;
    std::vector<uint8_t> owned_;
    const uint8_t* base_ = nullptr;

    static size_t compute_row_bytes(int head_dim, RowFormat fmt) {
        switch (fmt) {
            case RowFormat::BF16:      return static_cast<size_t>(head_dim) * 2;
            case RowFormat::F32:       return static_cast<size_t>(head_dim) * 4;
            case RowFormat::GGML_Q8_0: return static_cast<size_t>(head_dim / 32) * 34;
            case RowFormat::GGML_Q5_0: return static_cast<size_t>(head_dim / 32) * 22;
            default:                   return 0;
        }
    }

public:
    MappedNgramTable() = default;

    bool valid() const { return base_ != nullptr && num_rows_ > 0 && head_dim_ > 0; }
    int64_t num_rows() const { return num_rows_; }
    int head_dim() const { return head_dim_; }
    RowFormat format() const { return fmt_; }
    bool is_mapped() const { return static_cast<bool>(mapped_); }

    /// Try to mmap `[offset, offset + nbytes)` from `file_path`.
    bool open_mapped(const std::string& file_path, size_t offset, size_t nbytes,
                     int64_t num_rows, int head_dim, RowFormat fmt) {
        reset();
        const size_t rb = compute_row_bytes(head_dim, fmt);
        if (rb == 0 || num_rows <= 0 || nbytes < static_cast<size_t>(num_rows) * rb) {
            return false;
        }
        if (!mapped_.open(file_path, offset, nbytes)) {
            return false;
        }
        num_rows_ = num_rows;
        head_dim_ = head_dim;
        row_bytes_ = rb;
        fmt_ = fmt;
        base_ = mapped_.data();
        return true;
    }

    /// Fallback / unit-test initialization from an in-memory byte buffer.
    void init_from_memory(const uint8_t* data, size_t nbytes,
                          int64_t num_rows, int head_dim, RowFormat fmt) {
        reset();
        const size_t rb = compute_row_bytes(head_dim, fmt);
        if (rb == 0 || num_rows <= 0 || nbytes < static_cast<size_t>(num_rows) * rb) {
            throw std::runtime_error("MappedNgramTable: buffer too small for table dimensions");
        }
        owned_.assign(data, data + static_cast<size_t>(num_rows) * rb);
        num_rows_ = num_rows;
        head_dim_ = head_dim;
        row_bytes_ = rb;
        fmt_ = fmt;
        base_ = owned_.data();
    }

    void reset() {
        mapped_ = mapped_file();
        owned_.clear();
        base_ = nullptr;
        num_rows_ = 0;
        head_dim_ = 0;
        row_bytes_ = 0;
        fmt_ = RowFormat::NONE;
    }

    void prefetch(const int64_t* ids, size_t n) const {
        if (!mapped_) return;
        for (size_t i = 0; i < n; ++i) {
            int64_t r = ids[i];
            if (r >= 0 && r < num_rows_) {
                mapped_.will_need(static_cast<size_t>(r) * row_bytes_, row_bytes_);
            }
        }
    }

    /// Decode one row `row_id` into `dst[0 .. head_dim - 1]` (float32).
    void lookup_row(int64_t row_id, float* dst) const {
        if (!base_ || row_id < 0 || row_id >= num_rows_) {
            std::memset(dst, 0, static_cast<size_t>(head_dim_) * sizeof(float));
            return;
        }
        const uint8_t* row_ptr = base_ + static_cast<size_t>(row_id) * row_bytes_;
        if (fmt_ == RowFormat::BF16) {
            for (int i = 0; i < head_dim_; ++i) {
                uint16_t b;
                std::memcpy(&b, row_ptr + static_cast<size_t>(i) * 2, 2);
                dst[i] = bf16_bits_to_f32(b);
            }
        } else if (fmt_ == RowFormat::F32) {
            std::memcpy(dst, row_ptr, static_cast<size_t>(head_dim_) * sizeof(float));
        } else if (fmt_ == RowFormat::GGML_Q8_0) {
            const int n_blocks = head_dim_ / 32;
            for (int b = 0; b < n_blocks; ++b) {
                const uint8_t* blk = row_ptr + static_cast<size_t>(b) * 34;
                uint16_t d_bits;
                std::memcpy(&d_bits, blk, 2);
                const float scale = fp16_bits_to_f32(d_bits);
                const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2);
                float* out_b = dst + b * 32;
                for (int k = 0; k < 32; ++k) {
                    out_b[k] = scale * static_cast<float>(qs[k]);
                }
            }
        } else if (fmt_ == RowFormat::GGML_Q5_0) {
            const int n_blocks = head_dim_ / 32;
            for (int b = 0; b < n_blocks; ++b) {
                const uint8_t* blk = row_ptr + static_cast<size_t>(b) * 22;
                uint16_t d_bits;
                std::memcpy(&d_bits, blk, 2);
                const float scale = fp16_bits_to_f32(d_bits);
                uint32_t qh;
                std::memcpy(&qh, blk + 2, 4);
                const uint8_t* qs = blk + 6;
                float* out_b = dst + b * 32;
                for (int j = 0; j < 16; ++j) {
                    const int xh_0 = static_cast<int>((qh >> j) & 1u) << 4;
                    const int xh_1 = static_cast<int>((qh >> (j + 16)) & 1u) << 4;
                    const int x0 = (static_cast<int>(qs[j] & 0x0Fu) | xh_0) - 16;
                    const int x1 = (static_cast<int>(qs[j] >> 4) | xh_1) - 16;
                    out_b[j]      = static_cast<float>(x0) * scale;
                    out_b[j + 16] = static_cast<float>(x1) * scale;
                }
            }
        }
    }

    /// Lookup `[seq_len, ngram_heads]` IDs and concatenate into `[seq_len, ngram_heads * head_dim]`.
    void lookup_batch(const int64_t* ids, int seq_len, int ngram_heads, float* dst) const {
        prefetch(ids, static_cast<size_t>(seq_len) * ngram_heads);
        const int embed_dim = ngram_heads * head_dim_;
        for (int t = 0; t < seq_len; ++t) {
            for (int h = 0; h < ngram_heads; ++h) {
                lookup_row(
                    ids[static_cast<size_t>(t) * ngram_heads + h],
                    dst + static_cast<size_t>(t) * embed_dim + static_cast<size_t>(h) * head_dim_
                );
            }
        }
    }
};

// ---------------------------------------------------------------------------
// 4. Qwen4MoeTextPLELayer (Per-Layer N-gram Embedding + dilated causal conv1d)
// ---------------------------------------------------------------------------

struct PLEState {
    int state_len = 0;     // (ple_conv_kernel_size - 1) * ngram_size
    int hc_hidden = 0;
    std::vector<float> conv_state;     // [state_len, hc_hidden]
    std::vector<int64_t> token_ctx;    // [ngram_size - 1]

    void init(int conv_kernel_size, int ngram_size, int hc_hidden_in, int64_t eos_token_id) {
        state_len = (conv_kernel_size - 1) * ngram_size;
        hc_hidden = hc_hidden_in;
        conv_state.assign(static_cast<size_t>(state_len) * hc_hidden, 0.0f);
        token_ctx.assign(static_cast<size_t>(std::max(0, ngram_size - 1)), eos_token_id);
    }

    void reset(int64_t eos_token_id) {
        std::fill(conv_state.begin(), conv_state.end(), 0.0f);
        std::fill(token_ctx.begin(), token_ctx.end(), eos_token_id);
    }
};

/// Exact host implementation of Qwen4MoeTextPLELayer::forward.
///   hidden_states: [seq_len, hc_count * hidden_size]
///   ple_embeds:    [seq_len, ple_embed_dim] (from MappedNgramTable)
///   out:           [seq_len, hc_count * hidden_size] (the PLE residual delta to ADD to hidden_states)
///   conv_state:    [(conv_kernel_size - 1) * dilation, hc_hidden], updated in-place across prefill/decode!
///   conv1d_w:      [hc_hidden, conv_kernel_size] row-major
inline void ple_layer_forward(
    float* out,
    const float* hidden_states,
    const float* ple_embeds,
    const float* key_proj_w,      // [hc_hidden, ple_embed_dim]
    const float* value_proj_w,    // [hidden_size, ple_embed_dim]
    const float* norm_key_w,      // [hc_hidden]
    const float* norm_query_w,    // [hc_hidden]
    const float* norm_conv_w,     // [hc_hidden]
    const float* conv1d_w,        // [hc_hidden, conv_kernel_size]
    float* conv_state,            // [state_len, hc_hidden] where state_len = (conv_kernel_size - 1) * dilation
    int seq_len,
    int hidden_size,
    int hc_count,
    int ple_embed_dim,
    int conv_kernel_size,
    int conv_dilation,
    float eps = 1e-6f
) {
    const int hc_hidden = hc_count * hidden_size;
    const int state_len = (conv_kernel_size - 1) * conv_dilation;

    std::vector<float> key_raw(static_cast<size_t>(seq_len) * hc_hidden);
    std::vector<float> key_normed(static_cast<size_t>(seq_len) * hc_hidden);
    std::vector<float> value(static_cast<size_t>(seq_len) * hidden_size);
    std::vector<float> query_normed(static_cast<size_t>(seq_len) * hc_hidden);
    std::vector<float> gated_val(static_cast<size_t>(seq_len) * hc_hidden);
    std::vector<float> gated_val_normed(static_cast<size_t>(seq_len) * hc_hidden);

    linear_f32(key_raw.data(), ple_embeds, key_proj_w, seq_len, ple_embed_dim, hc_hidden);
    linear_f32(value.data(), ple_embeds, value_proj_w, seq_len, ple_embed_dim, hidden_size);

    qwen4_rms_norm_1plus(key_normed.data(), key_raw.data(), norm_key_w, seq_len, hc_hidden, hidden_size, eps);
    qwen4_rms_norm_1plus(query_normed.data(), hidden_states, norm_query_w, seq_len, hc_hidden, hidden_size, eps);

    const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(hidden_size));
    #pragma omp parallel for schedule(static) if (seq_len >= 4)
    for (int t = 0; t < seq_len; ++t) {
        const float* kt = key_normed.data() + static_cast<size_t>(t) * hc_hidden;
        const float* qt = query_normed.data() + static_cast<size_t>(t) * hc_hidden;
        const float* vt = value.data() + static_cast<size_t>(t) * hidden_size;
        float* gt = gated_val.data() + static_cast<size_t>(t) * hc_hidden;
        for (int c = 0; c < hc_count; ++c) {
            const float* kc = kt + static_cast<size_t>(c) * hidden_size;
            const float* qc = qt + static_cast<size_t>(c) * hidden_size;
            double dot = 0.0;
            for (int d = 0; d < hidden_size; ++d) {
                dot += static_cast<double>(kc[d]) * static_cast<double>(qc[d]);
            }
            float g = static_cast<float>(dot) * inv_sqrt_d;
            float sgn = (g > 0.0f) ? 1.0f : ((g < 0.0f) ? -1.0f : 0.0f);
            g = std::sqrt(std::max(std::fabs(g), 1e-6f)) * sgn;
            const float sig = sigmoid_f32(g);
            float* gc = gt + static_cast<size_t>(c) * hidden_size;
            for (int d = 0; d < hidden_size; ++d) {
                gc[d] = sig * vt[d];
            }
        }
    }

    qwen4_rms_norm_1plus(gated_val_normed.data(), gated_val.data(), norm_conv_w, seq_len, hc_hidden, hidden_size, eps);

    // Dilated causal depthwise conv1d + SiLU with recurrent state
    // full = [conv_state (state_len), gated_val_normed (seq_len)]
    const int full_len = state_len + seq_len;
    std::vector<float> full(static_cast<size_t>(full_len) * hc_hidden);
    if (state_len > 0 && conv_state != nullptr) {
        std::memcpy(full.data(), conv_state, static_cast<size_t>(state_len) * hc_hidden * sizeof(float));
    }
    std::memcpy(
        full.data() + static_cast<size_t>(state_len) * hc_hidden,
        gated_val_normed.data(),
        static_cast<size_t>(seq_len) * hc_hidden * sizeof(float)
    );

    // Update recurrent conv_state to the last `state_len` rows of `full`
    if (state_len > 0 && conv_state != nullptr) {
        std::memcpy(
            conv_state,
            full.data() + static_cast<size_t>(full_len - state_len) * hc_hidden,
            static_cast<size_t>(state_len) * hc_hidden * sizeof(float)
        );
    }

    #pragma omp parallel for schedule(static) if (seq_len * hc_hidden >= 4096)
    for (int t = 0; t < seq_len; ++t) {
        const float* gvt = gated_val.data() + static_cast<size_t>(t) * hc_hidden;
        float* ot = out + static_cast<size_t>(t) * hc_hidden;
        const int cur_idx = state_len + t;
        for (int ch = 0; ch < hc_hidden; ++ch) {
            const float* wch = conv1d_w + static_cast<size_t>(ch) * conv_kernel_size;
            float acc = 0.0f;
            for (int k = 0; k < conv_kernel_size; ++k) {
                const int src_t = cur_idx - (conv_kernel_size - 1 - k) * conv_dilation;
                acc += wch[k] * full[static_cast<size_t>(src_t) * hc_hidden + ch];
            }
            ot[ch] = gvt[ch] + silu_f32(acc);
        }
    }
}

// ---------------------------------------------------------------------------
// 5. Partial RoPE & QSA Indexer (4-token key compression + causal top-k)
// ---------------------------------------------------------------------------

/// Compute cos/sin for a single position `pos` (length = rope_dim / 2).
inline void compute_rope_cos_sin(
    float* cos_out,
    float* sin_out,
    int pos,
    const float* inv_freq,
    int rope_dim
) {
    const int half = rope_dim / 2;
    for (int i = 0; i < half; ++i) {
        const float angle = static_cast<float>(pos) * inv_freq[i];
        cos_out[i] = std::cos(angle);
        sin_out[i] = std::sin(angle);
    }
}

/// Apply HuggingFace partial RoPE in-place on `vec` of shape [num_heads, head_dim].
/// Rotates [0 .. rope_dim/2) with [rope_dim/2 .. rope_dim), leaving [rope_dim .. head_dim) untouched.
inline void apply_partial_rope_f32(
    float* vec,
    int num_heads,
    int head_dim,
    int rope_dim,
    const float* cos_half,
    const float* sin_half
) {
    const int half = rope_dim / 2;
    for (int h = 0; h < num_heads; ++h) {
        float* vh = vec + static_cast<size_t>(h) * head_dim;
        for (int i = 0; i < half; ++i) {
            const float x1 = vh[i];
            const float x2 = vh[i + half];
            const float c = cos_half[i];
            const float s = sin_half[i];
            vh[i]        = x1 * c - x2 * s;
            vh[i + half] = x2 * c + x1 * s;
        }
    }
}

/// QSA causal top-k compressed-block selection for a single query position `q_pos`
/// with `num_groups` compressed key groups of size `group_size` (default 4).
/// group_scores: [num_groups] = sum_h relu(q_h . k_c) / sqrt(index_head_dim).
/// Returns sorted physical KV token indices to attend to (at most token_budget + group_size - 1).
inline std::vector<int> qsa_select_kv_indices(
    const float* group_scores,
    int num_groups,
    int q_pos,
    int token_budget = 2048,
    int group_size = 4
) {
    const int query_count = q_pos + 1;
    const int complete_groups = std::min(num_groups, query_count / group_size);
    const int group_budget = token_budget / group_size;

    std::vector<int> group_ids(complete_groups);
    std::iota(group_ids.begin(), group_ids.end(), 0);

    if (complete_groups > group_budget) {
        std::nth_element(
            group_ids.begin(),
            group_ids.begin() + group_budget,
            group_ids.end(),
            [&](int a, int b) {
                if (group_scores[a] != group_scores[b]) return group_scores[a] > group_scores[b];
                return a < b;
            }
        );
        group_ids.resize(group_budget);
    }
    std::sort(group_ids.begin(), group_ids.end());

    std::vector<int> kv_indices;
    kv_indices.reserve(static_cast<size_t>(group_ids.size()) * group_size + group_size);
    for (int g : group_ids) {
        const int base = g * group_size;
        for (int o = 0; o < group_size; ++o) {
            kv_indices.push_back(base + o);
        }
    }
    // Append unfinished tail group (outside budget, matching include_tail=True)
    const int tail_start = complete_groups * group_size;
    for (int idx = tail_start; idx < query_count; ++idx) {
        kv_indices.push_back(idx);
    }
    return kv_indices;
}

struct QSAIndexerState {
    int head_dim = 128;
    int compress_ratio = 4;
    int rope_dim = 64;
    int tail_len = 0;
    std::vector<float> compressed_k;  // [num_complete_groups, head_dim]
    std::vector<float> tail_k;        // [compress_ratio, head_dim]
    std::vector<float> tail_cos;      // [rope_dim / 2]
    std::vector<float> tail_sin;      // [rope_dim / 2]

    void init(int head_dim_in, int compress_ratio_in, int rope_dim_in) {
        head_dim = head_dim_in;
        compress_ratio = compress_ratio_in;
        rope_dim = rope_dim_in;
        reset();
    }

    void reset() {
        tail_len = 0;
        compressed_k.clear();
        tail_k.assign(static_cast<size_t>(compress_ratio) * head_dim, 0.0f);
        tail_cos.assign(static_cast<size_t>(rope_dim / 2), 0.0f);
        tail_sin.assign(static_cast<size_t>(rope_dim / 2), 0.0f);
    }

    int num_complete_groups() const {
        return head_dim > 0 ? static_cast<int>(compressed_k.size()) / head_dim : 0;
    }
};

/// Exact host implementation of Qwen4MoeTextQSAIndexer::forward (single batch, causal text).
/// Updates `state` with the `seq_len` incoming tokens starting at position `past_len`
/// and fills `selected_indices_out[t]` with the KV token indices for query `t` (`0 .. seq_len - 1`).
inline void qsa_indexer_forward(
    std::vector<std::vector<int>>& selected_indices_out,
    QSAIndexerState& state,
    const float* hidden_states,   // [seq_len, hidden_size]
    const float* q_proj_w,        // [index_n_heads * index_head_dim, hidden_size]
    const float* k_proj_w,        // [index_kv_heads * index_head_dim, hidden_size] (index_kv_heads == 1)
    const float* q_norm_w,        // [index_head_dim]
    const float* k_norm_w,        // [index_head_dim]
    const float* inv_freq,        // [rope_dim / 2]
    int seq_len,
    int past_len,
    int hidden_size,
    int index_n_heads,
    int index_head_dim,
    int rope_dim,
    int token_budget,
    int compress_ratio,
    float eps = 1e-6f
) {
    const int q_dim = index_n_heads * index_head_dim;
    const int half_rope = rope_dim / 2;

    std::vector<float> q_raw(static_cast<size_t>(seq_len) * q_dim);
    std::vector<float> q_normed(static_cast<size_t>(seq_len) * q_dim);
    std::vector<float> k_raw(static_cast<size_t>(seq_len) * index_head_dim);

    linear_f32(q_raw.data(), hidden_states, q_proj_w, seq_len, hidden_size, q_dim);
    linear_f32(k_raw.data(), hidden_states, k_proj_w, seq_len, hidden_size, index_head_dim);

    // Per-head q_layernorm (1 + weight)
    qwen4_rms_norm_1plus(q_normed.data(), q_raw.data(), q_norm_w, seq_len, q_dim, index_head_dim, eps, true);

    std::vector<float> cos_buf(static_cast<size_t>(seq_len) * half_rope);
    std::vector<float> sin_buf(static_cast<size_t>(seq_len) * half_rope);
    for (int t = 0; t < seq_len; ++t) {
        compute_rope_cos_sin(
            cos_buf.data() + static_cast<size_t>(t) * half_rope,
            sin_buf.data() + static_cast<size_t>(t) * half_rope,
            past_len + t,
            inv_freq,
            rope_dim
        );
        apply_partial_rope_f32(
            q_normed.data() + static_cast<size_t>(t) * q_dim,
            index_n_heads,
            index_head_dim,
            rope_dim,
            cos_buf.data() + static_cast<size_t>(t) * half_rope,
            sin_buf.data() + static_cast<size_t>(t) * half_rope
        );
    }

    // Stream incoming raw keys into 4-token compression groups + persistent tail
    std::vector<float> k_mean(index_head_dim);
    std::vector<float> k_comp(index_head_dim);
    const float inv_group = 1.0f / static_cast<float>(compress_ratio);

    for (int t = 0; t < seq_len; ++t) {
        if (state.tail_len == 0) {
            std::memcpy(state.tail_cos.data(), cos_buf.data() + static_cast<size_t>(t) * half_rope, half_rope * sizeof(float));
            std::memcpy(state.tail_sin.data(), sin_buf.data() + static_cast<size_t>(t) * half_rope, half_rope * sizeof(float));
        }
        std::memcpy(
            state.tail_k.data() + static_cast<size_t>(state.tail_len) * index_head_dim,
            k_raw.data() + static_cast<size_t>(t) * index_head_dim,
            static_cast<size_t>(index_head_dim) * sizeof(float)
        );
        state.tail_len += 1;

        if (state.tail_len == compress_ratio) {
            std::fill(k_mean.begin(), k_mean.end(), 0.0f);
            for (int g = 0; g < compress_ratio; ++g) {
                const float* tk = state.tail_k.data() + static_cast<size_t>(g) * index_head_dim;
                for (int d = 0; d < index_head_dim; ++d) {
                    k_mean[d] += tk[d];
                }
            }
            for (int d = 0; d < index_head_dim; ++d) {
                k_mean[d] *= inv_group;
            }
            qwen4_rms_norm_1plus(k_comp.data(), k_mean.data(), k_norm_w, 1, index_head_dim, index_head_dim, eps);
            apply_partial_rope_f32(k_comp.data(), 1, index_head_dim, rope_dim, state.tail_cos.data(), state.tail_sin.data());
            state.compressed_k.insert(state.compressed_k.end(), k_comp.begin(), k_comp.end());
            state.tail_len = 0;
        }
    }

    const int total_groups = state.num_complete_groups();
    const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(index_head_dim));
    selected_indices_out.resize(seq_len);

    #pragma omp parallel for schedule(dynamic) if (seq_len >= 4)
    for (int t = 0; t < seq_len; ++t) {
        const int q_pos = past_len + t;
        const int complete_groups = std::min(total_groups, (q_pos + 1) / compress_ratio);
        const int group_budget = token_budget / compress_ratio;

        // Fast path: if all complete groups fit within the token budget, every token [0..q_pos] is selected.
        if (complete_groups <= group_budget) {
            selected_indices_out[t].resize(q_pos + 1);
            std::iota(selected_indices_out[t].begin(), selected_indices_out[t].end(), 0);
            continue;
        }

        std::vector<float> scores(complete_groups, 0.0f);
        const float* qt = q_normed.data() + static_cast<size_t>(t) * q_dim;
        for (int g = 0; g < complete_groups; ++g) {
            const float* kg = state.compressed_k.data() + static_cast<size_t>(g) * index_head_dim;
            float sum_relu = 0.0f;
            for (int h = 0; h < index_n_heads; ++h) {
                const float* qh = qt + static_cast<size_t>(h) * index_head_dim;
                float dot = 0.0f;
                for (int d = 0; d < index_head_dim; ++d) {
                    dot += qh[d] * kg[d];
                }
                if (dot > 0.0f) sum_relu += dot;
            }
            scores[g] = sum_relu * inv_sqrt_d;
        }
        selected_indices_out[t] = qsa_select_kv_indices(scores.data(), complete_groups, q_pos, token_budget, compress_ratio);
    }
}

// ---------------------------------------------------------------------------
// 6. Qwen4MoeTextGatedDeltaNet (Linear Attention: prefill & single-token step)
// ---------------------------------------------------------------------------

struct GatedDeltaNetState {
    int conv_state_len = 3;  // conv_kernel_size - 1
    int conv_dim = 0;        // 2 * key_dim + value_dim
    int num_v_heads = 0;
    int head_k_dim = 0;
    int head_v_dim = 0;
    std::vector<float> conv_state;  // [conv_state_len, conv_dim]
    std::vector<float> S;           // [num_v_heads, head_k_dim, head_v_dim]

    void init(int conv_kernel_size, int conv_dim_in, int num_v_heads_in, int head_k_dim_in, int head_v_dim_in) {
        conv_state_len = std::max(0, conv_kernel_size - 1);
        conv_dim = conv_dim_in;
        num_v_heads = num_v_heads_in;
        head_k_dim = head_k_dim_in;
        head_v_dim = head_v_dim_in;
        conv_state.assign(static_cast<size_t>(conv_state_len) * conv_dim, 0.0f);
        S.assign(static_cast<size_t>(num_v_heads) * head_k_dim * head_v_dim, 0.0f);
    }

    void reset() {
        std::fill(conv_state.begin(), conv_state.end(), 0.0f);
        std::fill(S.begin(), S.end(), 0.0f);
    }
};

struct GatedDeltaNetWeights {
    QuantLinearView qkv_proj;     // [conv_dim, D]
    QuantLinearView z_proj;       // [value_dim, D]
    QuantLinearView out_proj;     // [D, value_dim]
    const float* alpha_proj = nullptr;  // [num_v_heads, D]
    const float* beta_proj = nullptr;   // [num_v_heads, D]
    const float* conv1d_w = nullptr;    // [conv_dim, conv_kernel_size]
    const float* ssm_a = nullptr;       // [num_v_heads] (A_log when a_is_neg_exp==false, else -exp(A_log))
    const float* dt_bias = nullptr;     // [num_v_heads]
    const float* ssm_norm = nullptr;    // [head_v_dim]
    bool a_is_neg_exp = false;
    bool use_sigmoid_gate = true;       // Qwen4 config output_gate_type="sigmoid" (false -> "silu")
};

/// Prefill (arbitrary `seq_len >= 1`) for Qwen4MoeTextGatedDeltaNet.
/// Updates `state.conv_state` and `state.S` in-place.
inline void gated_deltanet_prefill(
    float* out,               // [seq_len, D]
    const float* x,           // [seq_len, D]
    GatedDeltaNetState& state,
    const GatedDeltaNetWeights& w,
    int seq_len,
    int D,
    int num_k_heads,
    int num_v_heads,
    int head_k_dim,
    int head_v_dim,
    int conv_kernel_size,
    float eps = 1e-6f
) {
    const int key_dim = num_k_heads * head_k_dim;
    const int value_dim = num_v_heads * head_v_dim;
    const int conv_dim = 2 * key_dim + value_dim;
    const int conv_state_len = conv_kernel_size - 1;
    const int group_ratio = num_v_heads / num_k_heads;

    std::vector<float> mixed_qkv(static_cast<size_t>(seq_len) * conv_dim);
    std::vector<float> z(static_cast<size_t>(seq_len) * value_dim);
    std::vector<float> a_raw(static_cast<size_t>(seq_len) * num_v_heads);
    std::vector<float> b_raw(static_cast<size_t>(seq_len) * num_v_heads);

    linear_quant_f32(mixed_qkv.data(), x, w.qkv_proj, seq_len);
    linear_quant_f32(z.data(), x, w.z_proj, seq_len);
    linear_f32(a_raw.data(), x, w.alpha_proj, seq_len, D, num_v_heads);
    linear_f32(b_raw.data(), x, w.beta_proj, seq_len, D, num_v_heads);

    // Causal depthwise conv1d (dilation=1) + SiLU with recurrent conv_state
    const int full_len = conv_state_len + seq_len;
    std::vector<float> full_qkv(static_cast<size_t>(full_len) * conv_dim);
    if (conv_state_len > 0) {
        std::memcpy(full_qkv.data(), state.conv_state.data(), static_cast<size_t>(conv_state_len) * conv_dim * sizeof(float));
    }
    std::memcpy(
        full_qkv.data() + static_cast<size_t>(conv_state_len) * conv_dim,
        mixed_qkv.data(),
        static_cast<size_t>(seq_len) * conv_dim * sizeof(float)
    );
    if (conv_state_len > 0) {
        std::memcpy(
            state.conv_state.data(),
            full_qkv.data() + static_cast<size_t>(full_len - conv_state_len) * conv_dim,
            static_cast<size_t>(conv_state_len) * conv_dim * sizeof(float)
        );
    }

    std::vector<float> conv_out(static_cast<size_t>(seq_len) * conv_dim);
    #pragma omp parallel for schedule(static) if (seq_len * conv_dim >= 4096)
    for (int t = 0; t < seq_len; ++t) {
        float* ot = conv_out.data() + static_cast<size_t>(t) * conv_dim;
        for (int ch = 0; ch < conv_dim; ++ch) {
            const float* wch = w.conv1d_w + static_cast<size_t>(ch) * conv_kernel_size;
            float acc = 0.0f;
            for (int k = 0; k < conv_kernel_size; ++k) {
                acc += wch[k] * full_qkv[static_cast<size_t>(t + k) * conv_dim + ch];
            }
            ot[ch] = silu_f32(acc);
        }
    }

    // Precompute -exp(A_log) (or use ssm_a directly if already -exp(A_log))
    std::vector<float> neg_exp_a(num_v_heads);
    for (int hv = 0; hv < num_v_heads; ++hv) {
        neg_exp_a[hv] = w.a_is_neg_exp ? w.ssm_a[hv] : -std::exp(w.ssm_a[hv]);
    }

    // Recurrent gated delta rule scan
    std::vector<float> core_out(static_cast<size_t>(seq_len) * value_dim);
    const float q_scale = 1.0f / std::sqrt(static_cast<float>(head_k_dim));
    std::vector<float> q_normed(key_dim);
    std::vector<float> k_normed(key_dim);

    for (int t = 0; t < seq_len; ++t) {
        const float* ct = conv_out.data() + static_cast<size_t>(t) * conv_dim;
        const float* q_raw_t = ct;
        const float* k_raw_t = ct + key_dim;
        const float* v_t = ct + 2 * key_dim;
        const float* at = a_raw.data() + static_cast<size_t>(t) * num_v_heads;
        const float* bt = b_raw.data() + static_cast<size_t>(t) * num_v_heads;
        float* ot = core_out.data() + static_cast<size_t>(t) * value_dim;

        // L2-normalize Q and K per head (eps=1e-6 matching HF l2norm), scale Q by 1/sqrt(head_k_dim)
        for (int hk = 0; hk < num_k_heads; ++hk) {
            const float* qh = q_raw_t + hk * head_k_dim;
            const float* kh = k_raw_t + hk * head_k_dim;
            float* qn = q_normed.data() + hk * head_k_dim;
            float* kn = k_normed.data() + hk * head_k_dim;
            float q_sq = 0.0f, k_sq = 0.0f;
            for (int d = 0; d < head_k_dim; ++d) {
                q_sq += qh[d] * qh[d];
                k_sq += kh[d] * kh[d];
            }
            const float q_inv = q_scale / std::sqrt(q_sq + 1e-6f);
            const float k_inv = 1.0f / std::sqrt(k_sq + 1e-6f);
            for (int d = 0; d < head_k_dim; ++d) {
                qn[d] = qh[d] * q_inv;
                kn[d] = kh[d] * k_inv;
            }
        }

        // Update each V head independently (parallelizable across num_v_heads)
        #pragma omp parallel for schedule(static) if (num_v_heads >= 8)
        for (int hv = 0; hv < num_v_heads; ++hv) {
            const int hk = hv / group_ratio;
            const float* qh = q_normed.data() + hk * head_k_dim;
            const float* kh = k_normed.data() + hk * head_k_dim;
            const float* vh = v_t + hv * head_v_dim;
            float* oh = ot + hv * head_v_dim;
            float* S_hv = state.S.data() + static_cast<size_t>(hv) * head_k_dim * head_v_dim;

            const float beta_hv = sigmoid_f32(bt[hv]);
            const float g_hv = neg_exp_a[hv] * softplus_f32(at[hv] + w.dt_bias[hv]);
            const float decay_hv = std::exp(g_hv);

            // Decay state & read kv_mem[dv] = sum_dk (S[dk, dv] * decay) * k[dk]
            std::vector<float> kv_mem(head_v_dim, 0.0f);
            for (int dk = 0; dk < head_k_dim; ++dk) {
                float* S_row = S_hv + static_cast<size_t>(dk) * head_v_dim;
                const float k_val = kh[dk];
                for (int dv = 0; dv < head_v_dim; ++dv) {
                    const float s_dec = S_row[dv] * decay_hv;
                    S_row[dv] = s_dec;
                    kv_mem[dv] += s_dec * k_val;
                }
            }

            // Delta update & query read: out[dv] = sum_dk S_new[dk, dv] * q[dk]
            std::vector<float> delta(head_v_dim);
            for (int dv = 0; dv < head_v_dim; ++dv) {
                delta[dv] = (vh[dv] - kv_mem[dv]) * beta_hv;
                oh[dv] = 0.0f;
            }
            for (int dk = 0; dk < head_k_dim; ++dk) {
                float* S_row = S_hv + static_cast<size_t>(dk) * head_v_dim;
                const float k_val = kh[dk];
                const float q_val = qh[dk];
                for (int dv = 0; dv < head_v_dim; ++dv) {
                    const float s_new = S_row[dv] + k_val * delta[dv];
                    S_row[dv] = s_new;
                    oh[dv] += s_new * q_val;
                }
            }
        }
    }

    // Gated RMSNorm (per V head) + output projection
    std::vector<float> normed_out(static_cast<size_t>(seq_len) * value_dim);
    qwen4_rms_norm_gated(
        normed_out.data(),
        core_out.data(),
        z.data(),
        w.ssm_norm,
        seq_len * num_v_heads,
        head_v_dim,
        eps,
        w.use_sigmoid_gate
    );
    linear_quant_f32(out, normed_out.data(), w.out_proj, seq_len);
}

/// Single-token decode step for Qwen4MoeTextGatedDeltaNet.
inline void gated_deltanet_step(
    float* out,               // [D]
    const float* x,           // [D]
    GatedDeltaNetState& state,
    const GatedDeltaNetWeights& w,
    int D,
    int num_k_heads,
    int num_v_heads,
    int head_k_dim,
    int head_v_dim,
    int conv_kernel_size,
    float eps = 1e-6f
) {
    gated_deltanet_prefill(
        out, x, state, w, 1, D, num_k_heads, num_v_heads, head_k_dim, head_v_dim, conv_kernel_size, eps
    );
}

// ---------------------------------------------------------------------------
// 7. Qwen4MoeTextAttention (QSA Full Attention: prefill & single-token step)
// ---------------------------------------------------------------------------

struct QSAAttentionWeights {
    QuantLinearView q_proj;          // [DQ, D] (or [2*DQ, D] if gate_proj is invalid & q_gate_interleaved)
    QuantLinearView gate_proj;       // [DQ, D] (split Q/Gate halves in Q4NX format)
    QuantLinearView k_proj;          // [DK, D]
    QuantLinearView v_proj;          // [DV, D]
    QuantLinearView o_proj;          // [D, DQ]
    const float* q_norm = nullptr;   // [DH]
    const float* k_norm = nullptr;   // [DH]
    const float* indexer_q_proj = nullptr;  // [indexer_n_heads * indexer_head_dim, D]
    const float* indexer_k_proj = nullptr;  // [indexer_kv_heads * indexer_head_dim, D]
    const float* indexer_q_norm = nullptr;  // [indexer_head_dim]
    const float* indexer_k_norm = nullptr;  // [indexer_head_dim]
    bool q_gate_interleaved = false;        // true only if raw HF [num_heads, 2, DH] layout
};

/// Prefill (arbitrary `seq_len >= 1`) for Qwen4MoeTextAttention with QSA Indexer.
///   k_cache, v_cache: [MAX_L, DK] / [MAX_L, DV] stored as raw BF16 (uint16_t) rows.
///   past_len: number of tokens already cached before this call.
inline void qsa_attention_prefill(
    float* out,               // [seq_len, D]
    const float* x,           // [seq_len, D]
    uint16_t* k_cache,        // [MAX_L, DK] bf16 bits
    uint16_t* v_cache,        // [MAX_L, DV] bf16 bits
    QSAIndexerState& idx_state,
    const QSAAttentionWeights& w,
    const float* inv_freq,    // [rope_dim / 2]
    int seq_len,
    int past_len,
    int max_len,
    int D,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int rope_dim,
    int indexer_n_heads,
    int indexer_head_dim,
    int indexer_budget,
    int indexer_compress_ratio,
    float eps = 1e-6f
) {
    const int DQ = num_heads * head_dim;
    const int DK = num_kv_heads * head_dim;
    const int DV = num_kv_heads * head_dim;
    const int num_kv_groups = num_heads / num_kv_heads;
    const int half_rope = rope_dim / 2;

    std::vector<float> q(static_cast<size_t>(seq_len) * DQ);
    std::vector<float> gate(static_cast<size_t>(seq_len) * DQ);
    std::vector<float> k(static_cast<size_t>(seq_len) * DK);
    std::vector<float> v(static_cast<size_t>(seq_len) * DV);

    if (w.q_gate_interleaved && !w.gate_proj.valid()) {
        std::vector<float> qg(static_cast<size_t>(seq_len) * 2 * DQ);
        linear_quant_f32(qg.data(), x, w.q_proj, seq_len);
        for (int t = 0; t < seq_len; ++t) {
            const float* src = qg.data() + static_cast<size_t>(t) * 2 * DQ;
            float* qt = q.data() + static_cast<size_t>(t) * DQ;
            float* gt = gate.data() + static_cast<size_t>(t) * DQ;
            for (int h = 0; h < num_heads; ++h) {
                std::memcpy(qt + h * head_dim, src + (2 * h) * head_dim, head_dim * sizeof(float));
                std::memcpy(gt + h * head_dim, src + (2 * h + 1) * head_dim, head_dim * sizeof(float));
            }
        }
    } else {
        linear_quant_f32(q.data(), x, w.q_proj, seq_len);
        linear_quant_f32(gate.data(), x, w.gate_proj, seq_len);
    }
    linear_quant_f32(k.data(), x, w.k_proj, seq_len);
    linear_quant_f32(v.data(), x, w.v_proj, seq_len);

    // Per-head Q/K RMSNorm (1 + weight)
    std::vector<float> q_normed(static_cast<size_t>(seq_len) * DQ);
    std::vector<float> k_normed(static_cast<size_t>(seq_len) * DK);
    qwen4_rms_norm_1plus(q_normed.data(), q.data(), w.q_norm, seq_len, DQ, head_dim, eps, true);
    qwen4_rms_norm_1plus(k_normed.data(), k.data(), w.k_norm, seq_len, DK, head_dim, eps, true);

    // Partial RoPE & write K/V into KV cache (BF16)
    std::vector<float> cos_half(half_rope);
    std::vector<float> sin_half(half_rope);
    for (int t = 0; t < seq_len; ++t) {
        const int pos = past_len + t;
        compute_rope_cos_sin(cos_half.data(), sin_half.data(), pos, inv_freq, rope_dim);
        apply_partial_rope_f32(q_normed.data() + static_cast<size_t>(t) * DQ, num_heads, head_dim, rope_dim, cos_half.data(), sin_half.data());
        apply_partial_rope_f32(k_normed.data() + static_cast<size_t>(t) * DK, num_kv_heads, head_dim, rope_dim, cos_half.data(), sin_half.data());

        if (pos < max_len) {
            uint16_t* kc_row = k_cache + static_cast<size_t>(pos) * DK;
            uint16_t* vc_row = v_cache + static_cast<size_t>(pos) * DV;
            const float* kt = k_normed.data() + static_cast<size_t>(t) * DK;
            const float* vt = v.data() + static_cast<size_t>(t) * DV;
            for (int d = 0; d < DK; ++d) kc_row[d] = f32_to_bf16_bits(kt[d]);
            for (int d = 0; d < DV; ++d) vc_row[d] = f32_to_bf16_bits(vt[d]);
        }
    }

    // QSA Indexer top-k KV selection
    std::vector<std::vector<int>> selected_indices;
    if (w.indexer_q_proj && w.indexer_k_proj && w.indexer_q_norm && w.indexer_k_norm) {
        qsa_indexer_forward(
            selected_indices,
            idx_state,
            x,
            w.indexer_q_proj,
            w.indexer_k_proj,
            w.indexer_q_norm,
            w.indexer_k_norm,
            inv_freq,
            seq_len,
            past_len,
            D,
            indexer_n_heads,
            indexer_head_dim,
            rope_dim,
            indexer_budget,
            indexer_compress_ratio,
            eps
        );
    } else {
        selected_indices.resize(seq_len);
        for (int t = 0; t < seq_len; ++t) {
            int n = std::min(past_len + t + 1, max_len);
            selected_indices[t].resize(n);
            std::iota(selected_indices[t].begin(), selected_indices[t].end(), 0);
        }
    }

    // GQA Attention over selected KV indices + sigmoid(gate) modulation
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    std::vector<float> attn_out(static_cast<size_t>(seq_len) * DQ, 0.0f);

    #pragma omp parallel for schedule(dynamic) collapse(2) if (seq_len * num_heads >= 8)
    for (int t = 0; t < seq_len; ++t) {
        for (int h = 0; h < num_heads; ++h) {
            const auto& kv_idx = selected_indices[t];
            const int n_kv = static_cast<int>(kv_idx.size());
            const int kv_h = h / num_kv_groups;
            const float* qh = q_normed.data() + static_cast<size_t>(t) * DQ + static_cast<size_t>(h) * head_dim;
            const float* gh = gate.data() + static_cast<size_t>(t) * DQ + static_cast<size_t>(h) * head_dim;
            float* oh = attn_out.data() + static_cast<size_t>(t) * DQ + static_cast<size_t>(h) * head_dim;

            std::vector<float> logits(n_kv);
            float max_score = -std::numeric_limits<float>::infinity();
            for (int i = 0; i < n_kv; ++i) {
                const int pos = kv_idx[i];
                if (pos < 0 || pos >= max_len) {
                    logits[i] = -std::numeric_limits<float>::infinity();
                    continue;
                }
                const uint16_t* kh_bf16 = k_cache + static_cast<size_t>(pos) * DK + static_cast<size_t>(kv_h) * head_dim;
                float dot = 0.0f;
                for (int d = 0; d < head_dim; ++d) {
                    dot += qh[d] * bf16_bits_to_f32(kh_bf16[d]);
                }
                float sc = dot * scale;
                logits[i] = sc;
                if (sc > max_score) max_score = sc;
            }

            float denom = 0.0f;
            for (int i = 0; i < n_kv; ++i) {
                float p = std::exp(logits[i] - max_score);
                logits[i] = p;
                denom += p;
            }
            const float inv_denom = denom > 0.0f ? (1.0f / denom) : 0.0f;

            std::fill(oh, oh + head_dim, 0.0f);
            for (int i = 0; i < n_kv; ++i) {
                const int pos = kv_idx[i];
                if (pos < 0 || pos >= max_len) continue;
                const float prob = logits[i] * inv_denom;
                const uint16_t* vh_bf16 = v_cache + static_cast<size_t>(pos) * DV + static_cast<size_t>(kv_h) * head_dim;
                for (int d = 0; d < head_dim; ++d) {
                    oh[d] += prob * bf16_bits_to_f32(vh_bf16[d]);
                }
            }

            // Output gate modulation: attn_out * sigmoid(gate)
            for (int d = 0; d < head_dim; ++d) {
                oh[d] *= sigmoid_f32(gh[d]);
            }
        }
    }

    linear_quant_f32(out, attn_out.data(), w.o_proj, seq_len);
}

/// Single-token decode step for Qwen4MoeTextAttention with QSA Indexer.
inline void qsa_attention_step(
    float* out,               // [D]
    const float* x,           // [D]
    uint16_t* k_cache,        // [MAX_L, DK] bf16 bits
    uint16_t* v_cache,        // [MAX_L, DV] bf16 bits
    QSAIndexerState& idx_state,
    const QSAAttentionWeights& w,
    const float* inv_freq,    // [rope_dim / 2]
    int pos,
    int max_len,
    int D,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int rope_dim,
    int indexer_n_heads,
    int indexer_head_dim,
    int indexer_budget,
    int indexer_compress_ratio,
    float eps = 1e-6f
) {
    qsa_attention_prefill(
        out, x, k_cache, v_cache, idx_state, w, inv_freq,
        1, pos, max_len, D, num_heads, num_kv_heads, head_dim, rope_dim,
        indexer_n_heads, indexer_head_dim, indexer_budget, indexer_compress_ratio, eps
    );
}

// ---------------------------------------------------------------------------
// 8. Qwen4MoeTextSparseMoeBlock (Top-K Routed Experts + Sigmoid-Gated Shared Expert)
// ---------------------------------------------------------------------------

struct SparseMoeWeights {
    const float* router_w = nullptr;            // [num_experts, D]
    const float* shared_expert_gate_w = nullptr; // [D]
    const QuantLinearWeight* gate_exps = nullptr;  // [num_experts * inter, D]
    const QuantLinearWeight* up_exps = nullptr;    // [num_experts * inter, D]
    const QuantLinearWeight* down_exps = nullptr;  // [num_experts * D, inter]
    QuantLinearView sh_gate;                       // [sh_inter, D]
    QuantLinearView sh_up;                         // [sh_inter, D]
    QuantLinearView sh_down;                       // [D, sh_inter]
};

inline void moe_block_forward(
    float* out,          // [seq_len, D]
    const float* x,      // [seq_len, D]
    const SparseMoeWeights& w,
    int seq_len,
    int D,
    int intermediate_size,
    int shared_intermediate_size,
    int num_experts,
    int top_k,
    bool norm_topk_prob = true
) {
    std::vector<float> router_logits(static_cast<size_t>(seq_len) * num_experts);
    linear_f32(router_logits.data(), x, w.router_w, seq_len, D, num_experts);

    // Compute top-k routing per token
    std::vector<int> topk_ids(static_cast<size_t>(seq_len) * top_k);
    std::vector<float> topk_weights(static_cast<size_t>(seq_len) * top_k);

    for (int t = 0; t < seq_len; ++t) {
        const float* row = router_logits.data() + static_cast<size_t>(t) * num_experts;
        float max_v = row[0];
        for (int e = 1; e < num_experts; ++e) max_v = std::max(max_v, row[e]);
        float denom = 0.0f;
        std::vector<float> probs(num_experts);
        for (int e = 0; e < num_experts; ++e) {
            probs[e] = std::exp(row[e] - max_v);
            denom += probs[e];
        }
        const float inv_denom = 1.0f / denom;
        for (int e = 0; e < num_experts; ++e) probs[e] *= inv_denom;

        std::vector<int> idx(num_experts);
        std::iota(idx.begin(), idx.end(), 0);
        std::partial_sort(
            idx.begin(), idx.begin() + top_k, idx.end(),
            [&](int a, int b) {
                if (probs[a] != probs[b]) return probs[a] > probs[b];
                return a < b;
            }
        );

        float sum_w = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            topk_ids[static_cast<size_t>(t) * top_k + k] = idx[k];
            topk_weights[static_cast<size_t>(t) * top_k + k] = probs[idx[k]];
            sum_w += probs[idx[k]];
        }
        if (norm_topk_prob && sum_w > 0.0f) {
            const float inv_sum = 1.0f / sum_w;
            for (int k = 0; k < top_k; ++k) {
                topk_weights[static_cast<size_t>(t) * top_k + k] *= inv_sum;
            }
        }
    }

    // Shared expert: sigmoid(x . shared_expert_gate_w) * down(silu(gate(x)) * up(x))
    std::vector<float> sh_gate_out(static_cast<size_t>(seq_len) * shared_intermediate_size);
    std::vector<float> sh_up_out(static_cast<size_t>(seq_len) * shared_intermediate_size);
    linear_quant_f32(sh_gate_out.data(), x, w.sh_gate, seq_len);
    linear_quant_f32(sh_up_out.data(), x, w.sh_up, seq_len);
    for (size_t i = 0; i < sh_gate_out.size(); ++i) {
        sh_gate_out[i] = silu_f32(sh_gate_out[i]) * sh_up_out[i];
    }
    linear_quant_f32(out, sh_gate_out.data(), w.sh_down, seq_len);

    for (int t = 0; t < seq_len; ++t) {
        const float* xt = x + static_cast<size_t>(t) * D;
        float gate_dot = 0.0f;
        for (int d = 0; d < D; ++d) {
            gate_dot += xt[d] * w.shared_expert_gate_w[d];
        }
        const float sh_scale = sigmoid_f32(gate_dot);
        float* ot = out + static_cast<size_t>(t) * D;
        for (int d = 0; d < D; ++d) {
            ot[d] *= sh_scale;
        }
    }

    // Routed experts: group tokens by active expert to maximize weight reuse during prefill
    std::vector<std::vector<std::pair<int, float>>> expert_tokens(num_experts);
    for (int t = 0; t < seq_len; ++t) {
        for (int k = 0; k < top_k; ++k) {
            int e = topk_ids[static_cast<size_t>(t) * top_k + k];
            float rw = topk_weights[static_cast<size_t>(t) * top_k + k];
            expert_tokens[e].emplace_back(t, rw);
        }
    }

    std::vector<float> exp_in;
    std::vector<float> exp_gate;
    std::vector<float> exp_up;
    std::vector<float> exp_out;

    for (int e = 0; e < num_experts; ++e) {
        const auto& toks = expert_tokens[e];
        if (toks.empty()) continue;
        const int nt = static_cast<int>(toks.size());

        exp_in.resize(static_cast<size_t>(nt) * D);
        exp_gate.resize(static_cast<size_t>(nt) * intermediate_size);
        exp_up.resize(static_cast<size_t>(nt) * intermediate_size);
        exp_out.resize(static_cast<size_t>(nt) * D);

        for (int i = 0; i < nt; ++i) {
            std::memcpy(
                exp_in.data() + static_cast<size_t>(i) * D,
                x + static_cast<size_t>(toks[i].first) * D,
                static_cast<size_t>(D) * sizeof(float)
            );
        }

        const auto g_view = w.gate_exps->slice_rows(e * intermediate_size, intermediate_size);
        const auto u_view = w.up_exps->slice_rows(e * intermediate_size, intermediate_size);
        const auto d_view = w.down_exps->slice_rows(e * D, D);

        linear_quant_f32(exp_gate.data(), exp_in.data(), g_view, nt);
        linear_quant_f32(exp_up.data(), exp_in.data(), u_view, nt);
        for (size_t i = 0; i < exp_gate.size(); ++i) {
            exp_gate[i] = silu_f32(exp_gate[i]) * exp_up[i];
        }
        linear_quant_f32(exp_out.data(), exp_gate.data(), d_view, nt);

        for (int i = 0; i < nt; ++i) {
            const int t = toks[i].first;
            const float rw = toks[i].second;
            float* ot = out + static_cast<size_t>(t) * D;
            const float* eo = exp_out.data() + static_cast<size_t>(i) * D;
            for (int d = 0; d < D; ++d) {
                ot[d] += rw * eo[d];
            }
        }
    }
}

}  // namespace qwen4_cpu
