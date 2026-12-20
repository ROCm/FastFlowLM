// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file modeling_muse_glimmer.hpp
/// \brief MuseGlimmer class
/// \author FastFlowLM Team
/// \date 2026-12-18
/// \note AutoModel wrapper for the Muse-Glimmer-1.5-30B engine (muse_glimmer_npu). A turn is a run of
///       messages, <|start|>assistant to=R<|message|>body, each addressed to a recipient: self is the
///       reasoning, user the answer, commentary text shown between calls, anything else a tool, called
///       with an <atem:function_calls> block. Reasoning and commentary end with <|eom|> and the turn
///       goes on; the answer and the last call end it with <|eot|>. The model always reasons;
///       reasoning_effort low / medium / high / xhigh (default) sets the template's "Reasoning
///       strength", none and minimal mean low, max means xhigh.
///       Images and videos go through the engine's own vision tower (vision_weight.q4nx in the model folder;
///       without it they are dropped with a warning): a message's "images" (data URLs or, from the CLI, file
///       names) and "videos" (a data:video/... URL, or {"frames": [image data URLs]}), see muse_glimmer_media.hpp.

#pragma once
#include "AutoModel/automodel.hpp"
#include "AutoModel/muse_glimmer_media.hpp"
#include "image/image_reader.hpp"

#include <memory>

/************              Muse Glimmer family            **************/
class MuseGlimmer : public AutoModel {
private:
    /// \brief the template's reasoning_effort: low, medium, high or xhigh
    std::string reasoning_effort = "xhigh";

    ImageReader image_reader_;
    /// \brief cap on the cells of one image, passed to the engine (0: its default, 1024; at most 4096);
    ///        FLM_MUSE_IMAGE_MAX_TOKENS sets it
    int image_max_tokens_ = 0;
    /// \brief cap on the frames read from one video (FLM_MUSE_VIDEO_MAX_FRAMES, 2..600; default 32)
    int video_max_frames_ = flm::muse_media::kDefaultVideoMaxFrames;
    /// \brief the video decoder (FFmpeg, loaded at run time on first use)
    std::shared_ptr<flm::d3::video::FrameBackend> video_backend_;

    /// \brief decode one image (a file name, or a base64 / data URL string)
    bool load_image(const std::string& source, bool base64, image_data_t& out);
    /// \brief decode and sample one video of a message's "videos"
    /// \throws ModelRequestError (400 / 422) when it cannot be read
    flm::muse_media::sampled_video_t load_video(const nlohmann::ordered_json& value, size_t index);

    /// \brief decode with the DFlash2 drafter (muse-glimmer1.5-dflash2:30b): 8-token blocks verified in one pass
    std::string _speculative_generate(chat_meta_info_t& meta_info, int length_limit, std::ostream& os,
                                      std::function<bool()> is_cancelled);

public:
    MuseGlimmer(flm_rt::device* npu_device_inst);

    void load_model(std::string model_path, json model_info, int default_context_length = -1, bool enable_preemption = false, const std::string& backend = "") override;
    bool insert(chat_meta_info_t& meta_info, lm_uniform_input_t& input, std::function<bool()> is_cancelled = [] { return false; }) override;
    std::string generate(chat_meta_info_t& meta_info, int length_limit, std::ostream& os, std::function<bool()> is_cancelled = [] { return false; }) override;
    std::string generate_with_prompt(chat_meta_info_t& meta_info, lm_uniform_input_t& input, int length_limit, std::ostream& os = std::cout) override;
    std::string apply_chat_template(nlohmann::ordered_json& messages, nlohmann::ordered_json tools = nlohmann::ordered_json::object(), bool continue_final_message = false) override;
    std::string show_profile() override;
    void clear_context() override;
    bool supports_continue_final_message() const override {
        return true;
    }

    /// \brief request settings the model loaded with (see AutoModel::save_request_settings)
    std::string loaded_reasoning_effort = "xhigh";
    void save_model_request_settings() override {
        loaded_reasoning_effort = this->reasoning_effort;
    }
    void restore_model_request_settings() override {
        this->configure_parameter("reasoning_effort", loaded_reasoning_effort);
    }

    /// \brief reasoning_effort (any OpenAI level), enable_think (false = low), toggle_think (low / xhigh),
    ///        plus the base-class ones
    bool configure_parameter(std::string parameter_name, const std::any& value) override;
    using AutoModel::configure_parameter;   // keep the typed template overload visible
};
