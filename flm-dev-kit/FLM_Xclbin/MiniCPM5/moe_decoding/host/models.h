// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#ifndef __MODELS_H__
#define __MODELS_H__
#include <string>
#include <cstdlib>
#include "typedef.hpp"

namespace model_list {
    /// \brief Where flm keeps its models: $FLM_MODEL_PATH/models, else ~/.config/flm/models.
    inline std::string flm_models_dir() {
        const char* root = std::getenv("FLM_MODEL_PATH");
        if (root && *root) return std::string(root) + "/models";
        const char* home = std::getenv("HOME");
        return std::string(home ? home : ".") + "/.config/flm/models";
    }

    enum model_t {
        MINICPM5_15B_A2_5B,
        UNKNOWN_MODEL
    };

    inline model_t get_model_type(const std::string& model_name) {
        if (model_name == "MINICPM5_15B_A2_5B") return MINICPM5_15B_A2_5B;
        else return UNKNOWN_MODEL;
    }

    /// \brief folder with the HF config.json
    inline std::string get_config_path(model_t model) {
        static const std::string base_path = flm_models_dir() + "/";
        switch (model) {
            case MINICPM5_15B_A2_5B:
                return base_path + "MiniCPM5-15B-A2.5B-NPU2";
            default:
                return "UNKNOWN_MODEL";
        }
    }

    /// \brief folder with model.q4nx (the flm model folder itself)
    inline std::string get_q4nx_path(model_t model) {
        switch (model) {
            case MINICPM5_15B_A2_5B:
                return get_config_path(model);
            default:
                return "UNKNOWN_MODEL";
        }
    }

    /// \brief per-layer activations (bf16 reference, generated outside the dev kit), in ref_dir
    inline std::string get_reference_path(model_t model, const std::string& ref_dir) {
        switch (model) {
            case MINICPM5_15B_A2_5B:
                return ref_dir + "/minicpm5_reference.safetensors";
            default:
                return "UNKNOWN_MODEL";
        }
    }

    /// \brief the same layers recomputed with the Q4_K weights from model.q4nx, attention
    ///        and MoE (generated outside the dev kit), one file per layer, in ref_dir
    inline std::string get_q4k_reference_path(model_t model, int layer_idx, const std::string& ref_dir) {
        switch (model) {
            case MINICPM5_15B_A2_5B:
                return ref_dir + "/minicpm5_layer_q4k_layer_" + std::to_string(layer_idx) + ".safetensors";
            default:
                return "UNKNOWN_MODEL";
        }
    }

    /// \brief must match BUILD_DIR in the Makefile
    inline std::string get_layer_xclbin_path(model_t model, bool attn_tap) {
        static const std::string base_path = "build/";
        static const std::string layer_suffix = "/xclbins/layer.xclbin";
        const std::string tap_suffix = attn_tap ? "_attn_tap" : "";
        switch (model) {
            case MINICPM5_15B_A2_5B:
                return base_path + "MINICPM5_15B_A2_5B" + tap_suffix + layer_suffix;

            default:
                return "UNKNOWN_MODEL";
        }
    }

    inline bool has_qk_norm(model_t model) {
        switch (model) {
            case MINICPM5_15B_A2_5B:
                return false;

            default:
                return false;
        }
    }

    /// \brief share of head_dim that RoPE rotates
    inline f32 get_rope_partial_factor(model_t model) {
        return 1.0f;
    }

    inline f32 get_rope_scaling(model_t model) {
        return 1.0f;
    }

    /// \brief config.json may keep it under rope_parameters, which LM_Config does not read
    inline double get_rope_theta(model_t model) {
        switch (model) {
            case MINICPM5_15B_A2_5B:
                return 5000000.0;
            default:
                return 10000.0;
        }
    }

    /// \brief expert width, must match INTERMEDIATE_SIZE in the model header
    inline int get_moe_intermediate_size(model_t model) {
        return 512;
    }

    /// \brief the model's real KV heads; the host duplicates each to fill the
    ///        kernel's NUM_KV_HEADS (4) attention CUs
    inline int get_model_kv_heads(model_t model) {
        return 2;
    }

} // namespace model_list

// Proj weight blocks in the int8-mmul kernel's order. Must match Q4K_INT8_MMUL in
// kernels/q4_core.h (a mismatch gives wrong outputs, not an error).
#define Q4K_INT8_MMUL 1
#endif
