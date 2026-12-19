// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file muse_glimmer_vision_npu.hpp
/// \brief the matrix products and the attention of the Muse-Glimmer-1.5 vision tower on the NPU
///
///   vision_mm_acc16.xclbin (dequant_mm_bfp16_acc16_512x1024, MODEL_TYPE VISION): every linear (patch 1176 -> 1536,
///     qkv 1536 -> 4608 as one product, proj 1536 -> 1536, fc1 1536 -> 8960 and fc2 8960 -> 1536 padded to 9216, the
///     adapter 6144 -> 4096 -> 4096 and the projection 4096 -> 6656), the bf16 weights packed once into bfp16 at
///     bind, the bias fused, rows padded to 512.
///   vision_attn.xclbin (FLM_Xclbin/VisionAttention, MODEL_TYPE MUSE_GLIMMER-VISION-ATTENTION): 16 heads x 96,
///     one batch per window (or one for the whole frame on the full layers), each padded to 512 and masked to its
///     real length; q / k / v side by side in the qkv product's [rows][4608] buffer, output [rows][1536].
///   The rotary position (rotate-half, 2D) is applied on the host between the two, on the bf16 qkv rows.
///   With muse_vision.switches beside vision_attn.xclbin (FLM_Xclbin/MuseGlimmer/vision_switches) and preemption
///     off, the attention runs inside vision_mm_acc16's hardware context (control-packet switches, see
///     muse_glimmer_vision_launch.hpp) and vision_attn.xclbin gets no context of its own.
#pragma once

#include <memory>
#include <string>

#include "muse_glimmer_vision.hpp"
#include "npu_utils/npu_utils.hpp"

namespace muse_vision {

struct npu_options {
    bool host_gelu = false;   ///< the exact (erf) GELU on the host; default: the kernel's tanh GELU fused into fc1 / adapter
    bool profile = false;     ///< print the time per stage after every image (stderr)
};

/// \brief the accel on vision_mm_acc16.xclbin and vision_attn.xclbin; npu must outlive it. Throws when the xclbins
///        cannot be registered.
std::unique_ptr<accel> make_npu_accel(npu_xclbin_manager* npu, const std::string& mm_xclbin, const std::string& attn_xclbin,
                                      const npu_options& opt = {});

}  // namespace muse_vision
