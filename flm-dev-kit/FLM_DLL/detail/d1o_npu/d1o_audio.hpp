// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file d1o_audio.hpp
/// \brief The d1-omni-600M audio encoder: NeMo's log-mel front end, 8x conv subsampling, a 17-layer FastConformer (512,
///        8 heads, relative positions), an MLP adapter into the trunk's 1024 and a residual correction. One prefix row
///        per 80 ms of a 16 kHz clip (0.5 s to 30 s).
///
/// Every linear and pointwise convolution runs on d1o_gemm. The host runs the mel front end, the 3 x 3 subsampling
/// convolutions, LayerNorm, the relative-position attention (its scores need a per-row shift of the position terms that
/// the attention kernel has no input for) and the depthwise convolution of each conformer layer.
///
/// A clip is one sequence, so no row is padding: the encoder runs on the clip's valid rows only, which is exactly what
/// upstream's masks leave of its padded batch.
#pragma once
#include <map>
#include <set>
#include <string>
#include <vector>

#include "d1o_gemm.hpp"
#include "d1o_util.hpp"

class d1o_audio {
public:
    /// loads the weights (`layers` conformer layers) and packs them on gemm
    d1o_audio(d1o::st_file& st, int layers, d1o_gemm& gemm, const std::string& dump_dir, bool prof);
    /// the prefix rows of a clip (d1o_npu::encode_audio): `rows(n)` x 1024. The caller holds the NPU array.
    std::vector<float> encode(const float* pcm, size_t n);
    /// the prefix rows of a clip of n samples
    static int rows(size_t n);

private:
    struct layer_t {
        std::vector<float> ff1_nw, ff1_nb, att_nw, att_nb, conv_nw, conv_nb, ff2_nw, ff2_nb, out_nw, out_nb;
        int ff1_1 = -1, ff1_2 = -1, qkv = -1, out = -1, pw1 = -1, pw2 = -1, ff2_1 = -1, ff2_2 = -1;
        std::vector<float> u, v;          // pos_bias_u, pos_bias_v [8][64]
        std::vector<float> pos_t;         // linear_pos of the relative positions, per head [8][64][POS_PITCH]
        std::vector<float> dw_w, dw_b;    // the depthwise convolution with BatchNorm folded in: [9][512], [512]
    };
    void mel(const float* pcm, int n, float* out) const;     // [n / 160][128]
    /// ConvSubsampling of `frames` mel rows into x_: \return its rows
    int subsample(const float* mel, int frames);
    void attention(const layer_t& L, const float* qkv, int T, float* o) const;
    /// C [M][ldc] += w2(act(w1 A)), fused unless w2 keeps A exact
    void mlp(const float* A, int lda, int M, int w1, d1o_gemm::epi act, int w2, float* C, int ldc);

    d1o_gemm& gemm_;
    std::string dump_dir_;
    bool prof_;
    std::set<int> exact_;       // the weights added with exact_a
    std::map<int, int> width_;  // each weight's N
    std::vector<float> a1_, a2_, a3_, a4_, x_, xs_, qkv_, o_, g_, hid_;   // scratch, grown as needed
    // front end
    std::vector<double> window_;           // hann(400), centred in the 512-point frame
    std::vector<float> fb_;                // the Slaney filterbank [128][257]
    std::vector<int> fb_lo_, fb_hi_;       // each filter's non-zero bins [lo, hi)
    // subsampling
    std::vector<float> c0_w_, c0_b_, c2_w_, c2_b_, c5_w_, c5_b_;   // 3 x 3 convs, channels last: [9][256], [256]
    int c3_ = -1, c6_ = -1, sub_out_ = -1;
    std::vector<layer_t> layers_;
    int ad1_ = -1, ad2_ = -1, res1_ = -1, res2_ = -1;
    std::vector<float> ad_nw_, ad_nb_, res_nw_, res_nb_;
};
