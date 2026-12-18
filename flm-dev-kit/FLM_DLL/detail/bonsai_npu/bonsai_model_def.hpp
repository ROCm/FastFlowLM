// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file bonsai_model_def.hpp
/// \brief shapes, YaRN rope table and weight layout of the Bonsai-8B engine
/// \note  Qwen3-8B shape, every linear weight (and the embedding and lm_head) 1-bit (GGUF Q1_0).
///        The package (FLM_Q4NX_Converter, -f bonsai-8b) stores the linears and the lm_head already
///        in the layer kernel's order: 32 x 256 blocks of 1152 B, band pairs interleaved by column
///        block. So they go into the BOs as they are, with no reorder_cpy.
#ifndef __BONSAI_MODEL_DEF_HPP__
#define __BONSAI_MODEL_DEF_HPP__
#include <algorithm>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
#include "lm_config.hpp"
#include "tensor_utils/q4_npu_eXpress.hpp"

namespace bonsai {

/// @brief one 1-bit block: 32 rows x 256 columns, 128 B of fp16 scales then 1024 B of signs
constexpr int Q1_ROWS = 32;
constexpr int Q1_COLS = 256;
constexpr size_t Q1_BLOCK_BYTES = 1152;
/// @brief one GGUF Q1_0 group of the embedding: fp16 d, then 128 sign bits
constexpr int Q1_0_GROUP = 128;
constexpr size_t Q1_0_GROUP_BYTES = 18;

inline size_t q1_bytes(size_t rows, size_t cols) {
    return rows / Q1_ROWS * (cols / Q1_COLS) * Q1_BLOCK_BYTES;
}

/// @brief exact fp16 -> fp32 in integer math (no F16C, no FTZ: subnormals stay exact)
inline float fp16_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t)(h & 0x8000) << 16;
    uint32_t exp = (h >> 10) & 0x1F;
    uint32_t mant = h & 0x3FF;
    uint32_t bits;
    if (exp == 0x1F) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else if (exp != 0) {
        bits = sign | ((exp + 112) << 23) | (mant << 13);
    } else if (mant == 0) {
        bits = sign;
    } else {
        int e = -1;
        do { mant <<= 1; e++; } while ((mant & 0x400) == 0);
        bits = sign | ((uint32_t)(112 - e) << 23) | ((mant & 0x3FF) << 13);
    }
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

/// @brief fp32 -> bf16 bits, round to nearest even (NaN kept quiet)
inline uint16_t f32_to_bf16_bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t)((u >> 16) | 0x40);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

inline bf16 bf16_from_bits(uint16_t b) {
    bf16 v;
    std::memcpy(static_cast<void*>(&v), &b, 2);
    return v;
}

inline bf16 to_bf16_rne(float f) { return bf16_from_bits(f32_to_bf16_bits(f)); }

/// @brief an fp16 scale the kernels take exactly: normal (exponent 1..30) and a bf16 number (low 3
///        mantissa bits 0; the prefill matmul's default build multiplies by d in bf16)
inline bool scale_ok(uint16_t h) {
    const uint32_t exp = (h >> 10) & 0x1F;
    return exp != 0 && exp != 0x1F && (h & 0x7) == 0;
}

/// @brief threads for every Bonsai host omp loop: BONSAI_HOST_THREADS if set, else OMP_NUM_THREADS's value
///        if set, else half of omp_get_max_threads() (bonsai_npu.cpp)
int host_threads();

/// @brief scales that fail scale_ok, counted over @p count records of @p stride bytes, each
///        starting with @p per_record fp16 scales; @p first = the first bad record, or -1
inline size_t count_bad_scales(const u8* data, size_t count, size_t stride, size_t per_record, int64_t& first) {
    size_t bad = 0;
    int64_t first_bad = -1;
    #pragma omp parallel for num_threads(bonsai::host_threads()) schedule(static) reduction(+ : bad)
    for (int64_t r = 0; r < (int64_t)count; r++) {
        const u8* rec = data + (size_t)r * stride;
        size_t here = 0;
        for (size_t i = 0; i < per_record; i++) {
            const uint16_t h = (uint16_t)(rec[2 * i] | (rec[2 * i + 1] << 8));
            here += scale_ok(h) ? 0 : 1;
        }
        if (here) {
            #pragma omp critical(bonsai_bad_scale)
            if (first_bad < 0 || r < first_bad) first_bad = r;
        }
        bad += here;
    }
    first = first_bad;
    return bad;
}

/// @brief count_bad_scales over a 1-bit block tensor in DDR order (band pairs interleaved per
///        column block), only rows < @p valid_rows (the lm_head's pad rows have scale 0)
inline size_t count_bad_block_scales(const u8* data, size_t rows, size_t cols, size_t valid_rows, int64_t& first_row) {
    const size_t col_blocks = cols / Q1_COLS;
    const int64_t blocks = (int64_t)(rows / Q1_ROWS * col_blocks);
    size_t bad = 0;
    int64_t first_bad = -1;
    #pragma omp parallel for num_threads(bonsai::host_threads()) schedule(static) reduction(+ : bad)
    for (int64_t b = 0; b < blocks; b++) {
        const size_t within = (size_t)b % (2 * col_blocks);
        const size_t band = (size_t)b / (2 * col_blocks) * 2 + within % 2;
        const u8* blk = data + (size_t)b * Q1_BLOCK_BYTES;
        size_t here = 0;
        int64_t row_here = -1;
        for (int i = 0; i < 2 * Q1_ROWS; i++) {
            const size_t row = band * Q1_ROWS + i % Q1_ROWS;
            const uint16_t h = (uint16_t)(blk[2 * i] | (blk[2 * i + 1] << 8));
            if (row < valid_rows && !scale_ok(h)) {
                here++;
                if (row_here < 0 || (int64_t)row < row_here) row_here = (int64_t)row;
            }
        }
        if (here) {
            #pragma omp critical(bonsai_bad_scale)
            if (first_bad < 0 || row_here < first_bad) first_bad = row_here;
        }
        bad += here;
    }
    first_row = first_bad;
    return bad;
}

/// @brief the model's shapes and its rope, from config.json
struct bonsai_desc {
    /// @brief up and gate are interleaved in slabs of this many rows (the layer kernel's
    ///        GLU_SLICE / 2): slab 2s = up rows [512 s, 512 s + 512), slab 2s + 1 = the gate rows
    static constexpr int UP_GATE_SLAB = 512;
    /// @brief the converter pads the lm_head to a multiple of this many rows (151,669 -> 155,648)
    static constexpr uint32_t LM_HEAD_ROW_GRAIN = 8192;

    uint32_t num_hidden_layers = 0;
    uint32_t D = 0;
    uint32_t DH = 0;
    uint32_t DQ = 0;
    uint32_t DK = 0;
    uint32_t DV = 0;
    uint32_t num_heads = 0;
    uint32_t num_kv_heads = 0;
    uint32_t num_kv_groups = 0;
    uint32_t intermediate_size = 0;
    uint32_t vocab_size = 0;
    uint32_t vocab_size_padded = 0;
    f32 rms_norm_eps = 1e-6f;
    f32 attn_scale = 0.0f;
    f32 rope_theta = 0.0f;
    std::string rope_type;
    f32 rope_factor = 1.0f;
    uint32_t rope_original_max = 0;
    /// @brief YaRN multiplies cos and sin by this (1 for plain rope)
    f32 rope_mscale = 1.0f;
    /// @brief per rotation pair j in [0, DH/2): plain, YaRN-interpolated or blended frequency
    std::vector<f32> inv_freq;

    // byte offsets in one layer's weight BO, the order the layer sequence streams them
    size_t off_upgate = 0;
    size_t off_down = 0;
    size_t off_k = 0;
    size_t off_v = 0;
    size_t off_q = 0;
    size_t off_o = 0;
    size_t proj_bytes = 0;
    size_t lm_head_bytes = 0;

    void build(const LM_Config& config) {
        num_hidden_layers = config.get("num_hidden_layers");
        D = config.get("hidden_size");
        num_heads = config.get("num_attention_heads");
        num_kv_heads = config.get("num_key_value_heads", num_heads);
        DH = config.get("head_dim", D / num_heads);
        DQ = DH * num_heads;
        DK = DH * num_kv_heads;
        DV = DH * num_kv_heads;
        num_kv_groups = num_heads / num_kv_heads;
        intermediate_size = config.get("intermediate_size");
        vocab_size = config.get("vocab_size");
        vocab_size_padded = (vocab_size + LM_HEAD_ROW_GRAIN - 1) / LM_HEAD_ROW_GRAIN * LM_HEAD_ROW_GRAIN;
        rms_norm_eps = config.get<f32>("rms_norm_eps", 1e-6f);
        attn_scale = 1.0f / std::sqrt((f32)DH);
        _build_rope(config);

        off_upgate = 0;
        off_down = off_upgate + q1_bytes(2 * (size_t)intermediate_size, D);
        off_k = off_down + q1_bytes(D, intermediate_size);
        off_v = off_k + q1_bytes(DK, D);
        off_q = off_v + q1_bytes(DV, D);
        off_o = off_q + q1_bytes(DQ, D);
        proj_bytes = off_o + q1_bytes(D, DQ);
        lm_head_bytes = q1_bytes(vocab_size_padded, D);

        if (D % Q1_COLS || DQ % Q1_COLS || intermediate_size % UP_GATE_SLAB || DK % 512 || DQ % 512 || D % 512) {
            throw std::runtime_error("bonsai_npu: a dimension is not a multiple of the 1-bit block / 512-row round");
        }

        DEBUG_BLOCK(1,
        std::cout << "================ bonsai_desc ================" << std::endl;
        std::cout << std::left << std::setw(28) << "num_hidden_layers" << " = " << num_hidden_layers << std::endl;
        std::cout << std::left << std::setw(28) << "D (hidden_size)" << " = " << D << std::endl;
        std::cout << std::left << std::setw(28) << "DH (head_dim)" << " = " << DH << std::endl;
        std::cout << std::left << std::setw(28) << "num_heads / num_kv_heads" << " = " << num_heads << " / " << num_kv_heads << std::endl;
        std::cout << std::left << std::setw(28) << "intermediate_size" << " = " << intermediate_size << std::endl;
        std::cout << std::left << std::setw(28) << "vocab_size / padded" << " = " << vocab_size << " / " << vocab_size_padded << std::endl;
        std::cout << std::left << std::setw(28) << "rms_norm_eps" << " = " << rms_norm_eps << std::endl;
        std::cout << std::left << std::setw(28) << "rope_type" << " = " << (rope_type.empty() ? "<none>" : rope_type) << std::endl;
        std::cout << std::left << std::setw(28) << "rope_theta" << " = " << rope_theta << std::endl;
        std::cout << std::left << std::setw(28) << "rope_factor / original_max" << " = " << rope_factor << " / " << rope_original_max << std::endl;
        std::cout << std::left << std::setw(28) << "rope_mscale" << " = " << std::setprecision(9) << rope_mscale << std::endl;
        std::cout << "inv_freq / plain:";
        for (uint32_t j = 0; j < DH / 2; j++) {
            std::cout << " " << std::setprecision(4) << inv_freq[j] * std::pow((double)rope_theta, 2.0 * j / DH);
        }
        std::cout << std::endl << "=============================================" << std::endl;
        )
    }

    /// @brief plain rope, or YaRN as transformers' _compute_yarn_parameters does it
    ///        (beta_fast 32, beta_slow 1, truncate, attention factor 0.1 ln(factor) + 1)
    void _build_rope(const LM_Config& config) {
        rope_theta = config.get<f32>("rope_theta", 10000.0f);
        const nlohmann::json& rp = config._json_config.contains("rope_parameters") ? config.sub("rope_parameters")
                                                                                   : config.sub("rope_scaling");
        rope_type = cfg_get<std::string>(rp, "rope_type", cfg_get<std::string>(rp, "type", std::string("")));
        rope_theta = cfg_get<f32>(rp, "rope_theta", rope_theta);
        const uint32_t half = DH / 2;
        inv_freq.resize(half);
        std::vector<double> plain(half);
        for (uint32_t j = 0; j < half; j++) {
            plain[j] = 1.0 / std::pow((double)rope_theta, (double)(2 * j) / DH);
        }
        rope_mscale = 1.0f;
        if (rope_type.empty() || rope_type == "default") {
            for (uint32_t j = 0; j < half; j++) inv_freq[j] = (f32)plain[j];
            return;
        }
        if (rope_type != "yarn") {
            throw std::runtime_error("bonsai_npu: unsupported rope_type " + rope_type);
        }
        rope_factor = cfg_get<f32>(rp, "factor", 1.0f);
        rope_original_max = cfg_get<uint32_t>(rp, "original_max_position_embeddings", config.get("max_position_embeddings"));
        const double beta_fast = cfg_get<double>(rp, "beta_fast", 32.0);
        const double beta_slow = cfg_get<double>(rp, "beta_slow", 1.0);
        const bool truncate = cfg_get<bool>(rp, "truncate", true);
        const double attention_factor = cfg_get<double>(rp, "attention_factor", 0.0);
        rope_mscale = (f32)(attention_factor > 0.0 ? attention_factor
                                                   : (rope_factor <= 1.0f ? 1.0 : 0.1 * std::log((double)rope_factor) + 1.0));

        auto correction_dim = [&](double rotations) {
            return DH * std::log(rope_original_max / (rotations * 2.0 * 3.14159265358979323846)) / (2.0 * std::log((double)rope_theta));
        };
        double low = correction_dim(beta_fast);
        double high = correction_dim(beta_slow);
        if (truncate) {
            low = std::floor(low);
            high = std::ceil(high);
        }
        low = std::max(low, 0.0);
        high = std::min(high, (double)DH - 1);
        if (low == high) high += 0.001;
        for (uint32_t j = 0; j < half; j++) {
            const double ramp = std::clamp((j - low) / (high - low), 0.0, 1.0);
            const double extrapolation = 1.0 - ramp;
            const double interpolated = plain[j] / rope_factor;
            inv_freq[j] = (f32)(interpolated * (1.0 - extrapolation) + plain[j] * extrapolation);
        }
    }

    /// @brief cos and sin of one position, already times rope_mscale and rounded to bf16 (what
    ///        transformers feeds a bf16 model, and what the layer kernel's rope table holds)
    void rope_row(int pos, bf16* cos_out, bf16* sin_out) const {
        for (uint32_t j = 0; j < DH / 2; j++) {
            const float angle = inv_freq[j] * (float)pos;
            cos_out[j] = to_bf16_rne((float)std::cos((double)angle) * rope_mscale);
            sin_out[j] = to_bf16_rne((float)std::sin((double)angle) * rope_mscale);
        }
    }

    /// @brief one embedding row (GGUF Q1_0: per 128 values fp16 d, then 128 sign bits, LSB
    ///        first, 1 = +d) as bf16. Every d of this model is a bf16 number, so it is exact.
    void embed_row(const u8* q1_0_row, bf16* out) const {
        for (uint32_t g = 0; g < D / Q1_0_GROUP; g++) {
            const u8* grp = q1_0_row + (size_t)g * Q1_0_GROUP_BYTES;
            const uint16_t h = (uint16_t)(grp[0] | (grp[1] << 8));
            const bf16 pos = to_bf16_rne(fp16_to_f32(h));
            const bf16 neg = to_bf16_rne(-fp16_to_f32(h));
            for (int k = 0; k < Q1_0_GROUP; k++) {
                const bool bit = (grp[2 + k / 8] >> (k % 8)) & 1;
                out[(size_t)g * Q1_0_GROUP + k] = bit ? pos : neg;
            }
        }
    }

    /// @brief one layer's weights into its BOs, straight from the package bytes
    /// @note  up and gate are interleaved in UP_GATE_SLAB-row slabs. A slab is 16 bands, so the
    ///        band-pair order the converter wrote stays inside it and the bytes copy as they are.
    void load_layer(int layer, Q4NX& q4nx, buffer<u8>& proj, buffer<bf16>& rms, buffer<bf16>& rope) const {
        auto name = [&](const char* what) {
            return "model.layers." + std::to_string(layer) + "." + what;
        };
        auto load_at = [&](const char* what, size_t offset, size_t bytes) {
            const std::string n = name(what);
            if (q4nx.get_tensor_metadata(n).byte_size != bytes) {
                throw std::runtime_error("bonsai_npu: " + n + " has an unexpected size");
            }
            q4nx.load_weights(proj, n, offset);
        };
        load_at("self_attn.k_proj.weight", off_k, q1_bytes(DK, D));
        load_at("self_attn.v_proj.weight", off_v, q1_bytes(DV, D));
        load_at("self_attn.q_proj.weight", off_q, q1_bytes(DQ, D));
        load_at("self_attn.o_proj.weight", off_o, q1_bytes(D, DQ));
        load_at("mlp.down_proj.weight", off_down, q1_bytes(D, intermediate_size));
        {
            buffer<u8> up;
            buffer<u8> gate;
            q4nx.load_weights(up, name("mlp.up_proj.weight"));
            q4nx.load_weights(gate, name("mlp.gate_proj.weight"));
            const size_t slab = q1_bytes(UP_GATE_SLAB, D);
            const size_t slabs = intermediate_size / UP_GATE_SLAB;
            if (up.size() != slab * slabs || gate.size() != slab * slabs) {
                throw std::runtime_error("bonsai_npu: up/gate of layer " + std::to_string(layer) + " have an unexpected size");
            }
            u8* dst = proj.data() + off_upgate;
            for (size_t s = 0; s < slabs; s++) {
                std::memcpy(dst + (2 * s) * slab, up.data() + s * slab, slab);
                std::memcpy(dst + (2 * s + 1) * slab, gate.data() + s * slab, slab);
            }
        }
        auto load_norm = [&](const char* what, buffer<bf16>& out, size_t elems) {
            const std::string n = name(what);
            if (q4nx.get_tensor_metadata(n).byte_size != elems * sizeof(bf16)) {
                throw std::runtime_error("bonsai_npu: " + n + " is not " + std::to_string(elems) + " bf16 values");
            }
            q4nx.load_weights(out, n);
        };
        {
            buffer<bf16> pre;
            buffer<bf16> post;
            load_norm("input_layernorm.weight", pre, D);
            load_norm("post_attention_layernorm.weight", post, D);
            std::memcpy(rms.data(), pre.data(), D * sizeof(bf16));
            std::memcpy(rms.data() + D, post.data(), D * sizeof(bf16));
        }
        {
            buffer<bf16> qn;
            buffer<bf16> kn;
            load_norm("self_attn.q_norm.weight", qn, DH);
            load_norm("self_attn.k_norm.weight", kn, DH);
            std::memcpy(rope.data() + DH, qn.data(), DH * sizeof(bf16));
            std::memcpy(rope.data() + 2 * DH, kn.data(), DH * sizeof(bf16));
        }
        proj.sync_to_device();
        rms.sync_to_device();
        rope.sync_to_device();
    }
};

}  // namespace bonsai

#endif  // __BONSAI_MODEL_DEF_HPP__
