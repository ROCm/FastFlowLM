// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file d1o_npu.hpp
/// \brief d1-omni-600M (System One decisions over text, images and audio) on the NPU.
///
/// The model reads one request as a media prefix (image or audio embeddings, or none) followed by one token sequence
/// per question, and scores each question's options at its marker positions. The trunk (16 bidirectional LFM2 blocks)
/// runs the prefix once: media positions never read the text, so their keys, values and the last convolution input are
/// kept and every question's text reads them. The decision head (2 transformer layers and a scoring MLP) reads the
/// text positions of each question.
///
/// Images become the prefix through a SigLIP2 NaFlex tower and a pixel-unshuffle projector (encode_crops); audio through
/// a log-mel front end, a FastConformer, an adapter and a residual correction (encode_audio).
///
/// Matrix products and attention run on the NPU; norms, the short convolution, RoPE and the scoring MLP run on the host.
#pragma once
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "npu_utils/npu_utils.hpp"

/// one question of a request: its tokens (the text after the media prefix), where its options are scored, and its type
struct d1o_question {
    std::vector<int> ids;
    std::vector<int> markers;   ///< positions in ids
    int qtype = 0;              ///< 0 choice, 1 score, 2 noul (the head's type embedding)
};

/// one crop of an image (a tile or the thumbnail): ph x pw patches of 16 x 16 px, each patch's 768 values in (row,
/// column, channel) order, RGB scaled to [-1, 1]
struct d1o_crop {
    int ph = 0, pw = 0;
    std::vector<float> pixels;   ///< ph * pw * 768
};

/// \brief the crops the model reads of one image: LFM2-VL's smart resize, and for a large image up to ten 512 px tiles
///        before the thumbnail (torchvision's 8-bit bilinear antialiased resize, bit-exact)
/// \param rgb height rows of width * 3 bytes
std::vector<d1o_crop> d1o_image_crops(const uint8_t* rgb, int width, int height);

class d1o_npu {
public:
    /// \param model_dir the package folder (config.json, model.safetensors)
    /// \param xclbin_dir the folder of gemm.xclbin and attn.xclbin
    /// \param mgr the NPU the engine registers its xclbins on
    d1o_npu(const std::string& model_dir, const std::string& xclbin_dir, npu_xclbin_manager* mgr);
    ~d1o_npu();
    d1o_npu(const d1o_npu&) = delete;
    d1o_npu& operator=(const d1o_npu&) = delete;

    int hidden_size() const;
    /// \brief the head's raw score at each marker of each question (before the answer temperature)
    /// \param prefix P rows of hidden_size() floats: the media embeddings (nullptr when P is 0)
    std::vector<std::vector<float>> score(const float* prefix, int P, const std::vector<d1o_question>& questions);

    /// whether the package holds the vision tower and projector
    bool has_vision() const;
    /// \brief the media prefix of image crops (each image's tiles, then its thumbnail; images in order): (ph / 2) x (pw / 2)
    ///        rows of hidden_size() per crop. The vision weights load on the first call.
    std::vector<float> encode_crops(const std::vector<d1o_crop>& crops);

    /// whether the package holds the audio encoder
    bool has_audio() const;
    /// the prefix rows of a clip of n samples (one per 80 ms, of at most 30 s, at least 0.5 s)
    static int audio_rows(size_t n);
    /// \brief the media prefix of an audio clip: audio_rows(n) rows of hidden_size(). The audio weights load on the first call.
    /// \param pcm 16 kHz mono samples in [-1, 1] (16-bit PCM / 32768); past 30 s ignored, under 0.5 s zero-padded
    std::vector<float> encode_audio(const float* pcm, size_t n);

    struct Impl;

private:
    std::unique_ptr<Impl> impl_;
};
