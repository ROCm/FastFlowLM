// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file eg2_tower_config.hpp
/// \brief embedding_gemma2_npu: the vision and audio tower parameters, read from the package's HF-style
///        vision_config / audio_config. Member names follow the gemma4e engine's so the two towers stay easy to compare.
#pragma once
#include <cmath>
#include <string>
#include "lm_config.hpp"

namespace eg2_tower {

struct eg2_tower_cfg {
    // vision tower
    unsigned int GEMMA4E_VISION_NUM_HIDDEN_LAYERS = 16;
    unsigned int GEMMA4E_VISION_NUM_ATTENTION_HEADS = 12;
    unsigned int GEMMA4E_VISION_HIDDEN_SIZE = 768;
    unsigned int GEMMA4E_VISION_INTERMEDIATE_SIZE = 3072;
    unsigned int GEMMA4E_VISION_HEAD_DIM = 64;
    unsigned int GEMMA4E_VISION_PATCH_SIZE = 16;
    float GEMMA4E_ROPE_THETA = 100.0f;
    unsigned int GEMMA4E_POOLING_KERNEL_SIZE = 3;
    unsigned int GEMMA4E_POSITION_EMBEDDING_SIZE = 10240;
    unsigned int GEMMA4E_VISION_IMAGE_OUTPUT_SIZE = 512;   // embed_vision output, the text hidden size
    bool vision_use_clipped_linears = false;

    // audio tower
    unsigned int Gemma4E_Audio_HIDDEN_SIZE = 1024;
    unsigned int Gemma4E_Audio_INTERMEDIATE_SIZE = 4096;
    unsigned int Gemma4E_Audio_Multimodal_Output_SIZE = 1536;  // output_proj_dims
    unsigned int Gemma4E_Audio_language_projection_output_size = 512;
    unsigned int Gemma4E_Audio_attention_chunk_size = 12;
    unsigned int Gemma4E_Audio_attention_context_left = 13;
    unsigned int Gemma4E_Audio_attention_context_right = 0;
    unsigned int Gemma4E_Audio_num_attention_heads = 8;
    unsigned int Gemma4E_Audio_num_attention_layers = 12;
    unsigned int Gemma4E_Audio_conv1d_kernel_size = 5;
    unsigned int Gemma4E_Audio_conv1d_stride = 1;
    unsigned int Gemma4E_Audio_conv2d_kernel_size = 3;
    unsigned int Gemma4E_Audio_conv2d_Stride = 2;
    unsigned int Gemma4e_Audio_conv2d_Padding = 1;
    unsigned int Gemma4E_Audio_subsampling_conv_channels_0 = 128;
    unsigned int Gemma4E_Audio_subsampling_conv_channels_1 = 32;
    float Gemma4E_Audio_attention_softcap = 50.0f;
    float Gemma4E_Audio_residual_weight = 0.5f;

    // NPU matrix-multiply tiles of both towers (the packaged weights are pre-tiled for these)
    unsigned int MM_tile_M = 128;
    unsigned int MM_tile_K = 256;
    unsigned int MM_tile_N = 64;

    static eg2_tower_cfg from(const LM_Config& config) {
        eg2_tower_cfg c;
        const nlohmann::json& v = config.sub("vision_config");
        c.GEMMA4E_VISION_NUM_HIDDEN_LAYERS = v.value("num_hidden_layers", c.GEMMA4E_VISION_NUM_HIDDEN_LAYERS);
        c.GEMMA4E_VISION_NUM_ATTENTION_HEADS = v.value("num_attention_heads", c.GEMMA4E_VISION_NUM_ATTENTION_HEADS);
        c.GEMMA4E_VISION_HIDDEN_SIZE = v.value("hidden_size", c.GEMMA4E_VISION_HIDDEN_SIZE);
        c.GEMMA4E_VISION_INTERMEDIATE_SIZE = v.value("intermediate_size", c.GEMMA4E_VISION_INTERMEDIATE_SIZE);
        c.GEMMA4E_VISION_HEAD_DIM = v.value("head_dim", c.GEMMA4E_VISION_HEAD_DIM);
        c.GEMMA4E_VISION_PATCH_SIZE = v.value("patch_size", c.GEMMA4E_VISION_PATCH_SIZE);
        c.GEMMA4E_POOLING_KERNEL_SIZE = v.value("pooling_kernel_size", c.GEMMA4E_POOLING_KERNEL_SIZE);
        c.GEMMA4E_POSITION_EMBEDDING_SIZE = v.value("position_embedding_size", c.GEMMA4E_POSITION_EMBEDDING_SIZE);
        c.vision_use_clipped_linears = v.value("use_clipped_linears", c.vision_use_clipped_linears);
        if (v.contains("rope_parameters") && v["rope_parameters"].is_object())
            c.GEMMA4E_ROPE_THETA = v["rope_parameters"].value("rope_theta", c.GEMMA4E_ROPE_THETA);
        const nlohmann::json& t = config.sub("text_config");
        c.GEMMA4E_VISION_IMAGE_OUTPUT_SIZE = t.value("hidden_size", c.GEMMA4E_VISION_IMAGE_OUTPUT_SIZE);
        c.Gemma4E_Audio_language_projection_output_size = c.GEMMA4E_VISION_IMAGE_OUTPUT_SIZE;

        const nlohmann::json& a = config.sub("audio_config");
        c.Gemma4E_Audio_HIDDEN_SIZE = a.value("hidden_size", c.Gemma4E_Audio_HIDDEN_SIZE);
        c.Gemma4E_Audio_INTERMEDIATE_SIZE = a.value("intermediate_size", 4 * c.Gemma4E_Audio_HIDDEN_SIZE);
        c.Gemma4E_Audio_Multimodal_Output_SIZE = a.value("output_proj_dims", c.Gemma4E_Audio_Multimodal_Output_SIZE);
        c.Gemma4E_Audio_attention_chunk_size = a.value("attention_chunk_size", c.Gemma4E_Audio_attention_chunk_size);
        c.Gemma4E_Audio_attention_context_left = a.value("attention_context_left", c.Gemma4E_Audio_attention_context_left);
        c.Gemma4E_Audio_attention_context_right = a.value("attention_context_right", c.Gemma4E_Audio_attention_context_right);
        c.Gemma4E_Audio_num_attention_heads = a.value("num_attention_heads", c.Gemma4E_Audio_num_attention_heads);
        c.Gemma4E_Audio_num_attention_layers = a.value("num_hidden_layers", c.Gemma4E_Audio_num_attention_layers);
        c.Gemma4E_Audio_conv1d_kernel_size = a.value("conv_kernel_size", c.Gemma4E_Audio_conv1d_kernel_size);
        c.Gemma4E_Audio_attention_softcap = a.value("attention_logit_cap", c.Gemma4E_Audio_attention_softcap);
        c.Gemma4E_Audio_residual_weight = a.value("residual_weight", c.Gemma4E_Audio_residual_weight);
        if (a.contains("subsampling_conv_channels") && a["subsampling_conv_channels"].is_array()
            && a["subsampling_conv_channels"].size() == 2) {
            c.Gemma4E_Audio_subsampling_conv_channels_0 = a["subsampling_conv_channels"][0].get<unsigned int>();
            c.Gemma4E_Audio_subsampling_conv_channels_1 = a["subsampling_conv_channels"][1].get<unsigned int>();
        }
        return c;
    }
};

} // namespace eg2_tower
