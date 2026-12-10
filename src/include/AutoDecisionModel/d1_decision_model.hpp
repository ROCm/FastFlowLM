// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file d1_decision_model.hpp
/// \brief D1DecisionModel: System One decisions (`POST /v1/systemone`) from a LiquidAI d1 checkpoint (d1-omni:2b).
/// \note  The d1 contract (decision/d1_contract.hpp) builds every sequence and answer slot of a request; the engine
///        (d1_npu, in the lfm3_npu library) runs them in one pass and returns the final-norm hidden rows at the slots
///        (and at the state positions of a read); the host head scores them: option codes over their rows of the tied
///        embedding, reads by the parameter-free pointer (q.k / sqrt(D) over the state rows).
#pragma once

#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "decision/d1_contract.hpp"
#include "lm_config.hpp"
#include "npu_utils/npu_utils.hpp"

class d1_npu;
class Tokenizer;
struct DecisionReply;

class D1DecisionModel {
public:
    /// The longest sequence one question set makes (state + its questions); a longer one is refused (422).
    static constexpr int MAX_INPUT_TOKENS = 32768;
    /// Padded rows one engine pass takes; a request's sequences beyond it run in further passes.
    static constexpr int PASS_ROWS = 32768;

    D1DecisionModel(flm_rt::device* npu_device_inst, std::string model_tag);
    ~D1DecisionModel();

    /// A package directory: config.json (d1_* keys), tokenizer.json, tokenizer_config.json, calibration.json,
    /// model.q4nx and the xclbins of its folder.
    void load_model(const std::string& model_path, bool enable_preemption);
    /// One `POST /v1/systemone` body -> 200 {"answers", "usage"}, or 422 {"detail": message} for what the package
    /// refuses with its own message.
    DecisionReply system_one(const std::string& raw_body);
    void warmup();

    const std::string& model_tag() const { return tag_; }
    nlohmann::json modalities() const;
    std::vector<std::string> question_types() const;

    /// The scores of a plan's slots from the engine (the contract's Logits). Public for the rig.
    flm::d1::Logits score(const flm::d1::Plan& plan);

private:
    flm_rt::device* npu_device_inst_ = nullptr;
    std::string tag_;
    std::unique_ptr<npu_xclbin_manager> npu_;
    std::unique_ptr<LM_Config> config_;
    std::unique_ptr<Tokenizer> tokenizer_;
    std::unique_ptr<d1_npu> engine_;
    std::unique_ptr<flm::d1::Contract> contract_;
    std::vector<std::string> token_bytes_;   //!< each token's bytes (an added token's content)
    int hidden_ = 0;
    std::mutex turn_;                        //!< one request on the device at a time
};
