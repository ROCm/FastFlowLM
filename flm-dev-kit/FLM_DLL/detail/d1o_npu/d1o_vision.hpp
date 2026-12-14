// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file d1o_vision.hpp
/// \brief The d1-omni-600M vision tower (SigLIP2 NaFlex: 12 pre-norm layers of 768, 12 heads) and its projector (2 x 2
///        pixel unshuffle, Linear -> GELU -> Linear into the trunk's 1024).
///
/// Patch embedding, q|k|v, out_proj, the MLP and the projector run on d1o_gemm; attention on d1o_attn, one sequence per
/// crop (all crops in one call). The tower's 12 heads take columns 0-767 of the kernel's 16-head rows, and the kernel
/// runs those 12 only. LayerNorm and the position-embedding resize run on the host.
#pragma once
#include <map>
#include <string>
#include <vector>

#include "models/d1o/d1o_npu.hpp"
#include "d1o_attn.hpp"
#include "d1o_gemm.hpp"
#include "d1o_util.hpp"

class d1o_vision {
public:
    /// loads the weights (`layers` tower layers) and packs them on gemm
    d1o_vision(d1o::st_file& st, int layers, d1o_gemm& gemm, d1o_attn& attn, const std::string& dump_dir, bool prof);
    /// the prefix rows of the crops (d1o_npu::encode_crops); the caller holds the NPU array
    std::vector<float> encode(const std::vector<d1o_crop>& crops);

private:
    struct layer_t {
        std::vector<float> n1w, n1b, n2w, n2b;
        int qkv = -1, out = -1, fc1 = -1, fc2 = -1;
    };
    /// the 16 x 16 position embeddings resized to ph x pw (bilinear, antialiased), added into h
    void add_positions(int ph, int pw, float* h) const;

    d1o_gemm& gemm_;
    d1o_attn& attn_;
    std::string dump_dir_;
    bool prof_;
    int patch_ = -1, proj1_ = -1, proj2_ = -1;
    // the fused paths (all on unless D1O_VEXACT makes their bf16 hand-off inexact): q|k|v straight from the product's bf16
    // into the attention rows; the MLP and the projector through d1o_gemm::run_mlp
    bool qkv_raw_ = true, mlp_fused_ = true, proj_fused_ = true;
    std::vector<float> pos_;   // [16 * 16][768]
    std::vector<layer_t> layers_;
    std::vector<float> post_w_, post_b_;
    std::vector<float> h_, x_, buf_, hid_;   // scratch, grown as needed
};
