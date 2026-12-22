// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#ifndef __MODELS_H__
#define __MODELS_H__
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace model_list {
    enum model_t {
        SWEEP_NEXT_EDIT_1_5B,
        SWEEP_NEXT_EDIT_0_5B,
        UNKNOWN_MODEL
    };

    inline model_t get_model_type(const std::string& model_name) {
        if (model_name == "SWEEP_NEXT_EDIT_1_5B") return SWEEP_NEXT_EDIT_1_5B;
        if (model_name == "SWEEP_NEXT_EDIT_0_5B") return SWEEP_NEXT_EDIT_0_5B;
        return UNKNOWN_MODEL;
    }

    inline std::string get_model_path(model_t model) {
        switch (model) {
            case SWEEP_NEXT_EDIT_1_5B: return "q4nx_files/Sweep-Next-Edit-1.5B-NPU2";
            case SWEEP_NEXT_EDIT_0_5B: return "q4nx_files/Sweep-Next-Edit-0.5B-NPU2";
            default: return "UNKNOWN_MODEL";
        }
    }

    inline std::string get_reference_path(model_t model) {
        switch (model) {
            case SWEEP_NEXT_EDIT_1_5B: return "references/SWEEP_NEXT_EDIT_1_5B_ref.safetensors";
            case SWEEP_NEXT_EDIT_0_5B: return "references/SWEEP_NEXT_EDIT_0_5B_ref.safetensors";
            default: return "UNKNOWN_MODEL";
        }
    }

    inline std::string get_layer_xclbin_path(model_t model) {
        switch (model) {
            case SWEEP_NEXT_EDIT_1_5B: return "build/SWEEP_NEXT_EDIT_1_5B/xclbins/layer.xclbin";
            case SWEEP_NEXT_EDIT_0_5B: return "build/SWEEP_NEXT_EDIT_0_5B/xclbins/layer.xclbin";
            default: return "UNKNOWN_MODEL";
        }
    }

    inline bool has_qk_norm(model_t model) {
        return false;
    }

    inline bool has_qkv_bias(model_t model) {
        return model == SWEEP_NEXT_EDIT_1_5B || model == SWEEP_NEXT_EDIT_0_5B;
    }

    inline std::vector<float> get_model_rotary_frequencies(model_t model, float theta, int head_dim) {
        std::vector<float> inv_freq(head_dim / 2);
        for (int i = 0; i < head_dim / 2; i++) {
            float exponent = (float)(2 * i) / (float)head_dim;
            inv_freq[i] = 1.0f / std::pow(theta, exponent);
        }
        return inv_freq;
    }

    inline float get_rope_scaling(model_t model) {
        return 1.0f;
    }

    /// RTP buffer addresses, from build/<MODEL_TYPE>/xclbins/rtp_addresses.txt
    struct rtp_addresses_t {
        uint32_t rms_is_attn;
        uint32_t proj_is_attn;
        uint32_t attn_qk_L;
        uint32_t attn_kv_L;
    };

    inline rtp_addresses_t get_rtp_addresses(model_t model) {
        switch (model) {
            case SWEEP_NEXT_EDIT_1_5B: return {52224, 49664, 5120, 33536};
            case SWEEP_NEXT_EDIT_0_5B: return {51200, 49664, 3072, 33280};
            default: return {0, 0, 0, 0};
        }
    }

} // namespace model_list
#endif
