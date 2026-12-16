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
        GEMMA4_26B_A4B,
        UNKNOWN_MODEL
    };

    inline model_t get_model_type(const std::string& model_name) {
        if (model_name == "GEMMA4_26B_A4B") return GEMMA4_26B_A4B;
        else return UNKNOWN_MODEL;
    }

    /// \brief folder with the HF config.json (text_config inside) and model.q4nx
    inline std::string get_model_dir(model_t model) {
        static const std::string base_path = flm_models_dir() + "/";
        switch (model) {
            case GEMMA4_26B_A4B:
                return base_path + "Gemma4-26B-A4B-IT-NPU2";
            default:
                return "UNKNOWN_MODEL";
        }
    }

    /// \brief per-layer activations (bf16 reference, generated outside the dev kit), in ref_dir
    inline std::string get_reference_path(model_t model, const std::string& ref_dir) {
        switch (model) {
            case GEMMA4_26B_A4B:
                return ref_dir + "/gemma4_26b_a4b_reference.safetensors";
            default:
                return "UNKNOWN_MODEL";
        }
    }

    /// \brief the same layers recomputed with the Q4_K weights from model.q4nx
    ///        (generated outside the dev kit), one file per layer, in ref_dir
    inline std::string get_q4k_reference_path(model_t model, int layer_idx, const std::string& ref_dir) {
        switch (model) {
            case GEMMA4_26B_A4B:
                return ref_dir + "/gemma4_26b_a4b_layer_q4k_layer_" + std::to_string(layer_idx) + ".safetensors";
            default:
                return "UNKNOWN_MODEL";
        }
    }

    /// \brief must match BUILD_DIR in the Makefile
    inline std::string get_layer_xclbin_path(model_t model) {
        switch (model) {
            case GEMMA4_26B_A4B:
                return "build/GEMMA4_26B_A4B/xclbins/layer.xclbin";
            default:
                return "UNKNOWN_MODEL";
        }
    }

    /// \brief every 6th layer (5, 11, ..., 29) is global, the rest sliding
    inline bool is_sliding_layer(model_t model, int layer_idx) {
        return layer_idx % 6 != 5;
    }

    /// \brief sliding layers attend to this many tokens (themselves included)
    inline int get_sliding_window(model_t model) {
        return 1024;
    }

    /// \brief rotated share of the global head dim (the rest of the table is cos 1, sin 0)
    inline f32 get_global_rope_partial_factor(model_t model) {
        return 0.25f;
    }

    inline double get_rope_theta(model_t model, bool sliding) {
        return sliding ? 10000.0 : 1000000.0;
    }

    /// \brief expert width as the kernels see it (704 rows padded to 768),
    ///        INTERMEDIATE_SIZE in the model header
    inline int get_moe_intermediate_size(model_t model) {
        return 768;
    }

    /// \brief dense MLP width as the kernels see it (2112 padded to 2304), DENSE_SIZE
    inline int get_dense_size(model_t model) {
        return 2304;
    }

    /// \brief proj rows of a D-wide output, padded to whole proj rounds (MODEL_DIM_PAD)
    inline int get_model_dim_pad(model_t model) {
        return 3072;
    }

} // namespace model_list

// Proj weight blocks in the int8-mmul kernel's order. Must match Q4K_INT8_MMUL in
// kernels/q4_core.h (a mismatch gives wrong outputs, not an error).
#define Q4K_INT8_MMUL 1
#endif
