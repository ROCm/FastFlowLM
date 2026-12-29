// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file d1o_decision_model.hpp
/// \brief D1oDecisionModel: System One decisions (`POST /v1/systemone`) from LiquidAI d1-omni-600M (d1-omni:600m).
/// \note  The d1o contract (decision/d1o_contract.hpp) reads the request and builds one token sequence per question;
///        the engine (d1o_npu) runs the request's media prefix once, every question's text after it, and the
///        decision head, and returns the raw score at each option's marker; the contract turns them into answers.
///        Images are decoded on the host and cut into crops as the package's vision.preprocess does (the engine's
///        d1o_image_crops); an audio clip is decoded, averaged to mono and resampled to 16 kHz on the host (the
///        package takes 16 kHz mono samples and leaves that to its caller), then cut to 30 s by the engine.
#pragma once

#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "decision/d1o_contract.hpp"
#include "image/image_reader.hpp"
#include "npu_utils/npu_utils.hpp"

class d1o_npu;
struct d1o_crop;
class Tokenizer;
struct DecisionReply;

class D1oDecisionModel {
public:
    /// A picture's file or decoded data, and its pixels before any resize (this server's limits; the package has none).
    static constexpr long long MAX_IMAGE_BYTES = 32000000;
    static constexpr long long MAX_IMAGE_SOURCE_PIXELS = 16000000;
    /// An audio clip's file or decoded data (this server's limit; the engine reads the first 30 s).
    static constexpr long long MAX_AUDIO_BYTES = 256000000;
    /// The audio tower's sampling rate.
    static constexpr int AUDIO_RATE = 16000;

    D1oDecisionModel(flm_rt::device* npu_device_inst, std::string model_tag);
    ~D1oDecisionModel();

    /// A package directory: config.json, tokenizer.json, tokenizer_config.json, model.safetensors (with the vision
    /// tower and the audio encoder, or without either), and the xclbins of its folder.
    void load_model(const std::string& model_path, bool enable_preemption);
    /// One `POST /v1/systemone` body -> 200 {"model", "answers", "usage"}, or 422 {"detail": message} for what the package
    /// refuses (with its own message) and what this server refuses.
    DecisionReply system_one(const std::string& raw_body);
    void warmup();

    const std::string& model_tag() const { return tag_; }
    /// config.json's max_length: media rows and text together.
    int max_input_tokens() const { return contract_->config().max_length; }
    nlohmann::json modalities() const;
    std::vector<std::string> question_types() const;

private:
    flm_rt::device* npu_device_inst_ = nullptr;
    std::string tag_;
    std::unique_ptr<npu_xclbin_manager> npu_;
    std::unique_ptr<Tokenizer> tokenizer_;
    std::unique_ptr<d1o_npu> engine_;
    std::unique_ptr<flm::d1o::Contract> contract_;
    std::mutex turn_;   //!< one request on the device at a time
    ImageReader image_reader_;

    /// An image item (a file path, or base64 data), decoded, checked against the limits and cut into its crops.
    std::vector<d1o_crop> crops(const flm::d1::Media& m);
    /// The audio item, decoded, averaged to mono and resampled to 16 kHz.
    std::vector<float> clip(const flm::d1::Media& m);
};
