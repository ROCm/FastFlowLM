// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file modeling_qwen4.hpp
/// \brief Qwen4 class
/// \author FastFlowLM Team
/// \date 2026-12-04
/// \note AutoModel wrapper for the Qwen4-35B-A3B engine (qwen4_moe_npu): ChatML turns, a reasoning
///       effort (xhigh, high, low or off) read by the template, which always opens `<think>`, and
///       Qwen XML tool calls. Images go through the engine's vision tower (the Qwen3.6 one).

#pragma once
#include "AutoModel/automodel.hpp"
#include "models/qwen4_moe/flm/aie2p/qwen4_moe_npu.hpp"
#include "image/image_reader.hpp"
#include "image_process_utils/imageproc.hpp"
#include "image_process_utils/imageprocAVX512.hpp"

/************              Qwen4 family            **************/
class Qwen4 : public AutoModel {
private:
    /// the template's reasoning_effort: "xhigh", "high" (its default), "low" or "off"
    std::string effort = "high";

    // images (modeling_qwen4_image.cpp)
    ImageReader image_reader_;
    /// --img-pre-resize level: 0 none, 1..8 cap the height at 480, 720, 1080, 1440, 2160, 2880, 3240, 4320
    int image_pre_resize = 0;
    qwen4_moe_image_t load_image(const std::string& filename);
    qwen4_moe_image_t load_image_base64(const std::string& base64_string);
    /// \brief a decoded image: the pre-resize, then CHW pixels into result; false if the reorder failed
    bool finish_image(image_data_t& decoded, qwen4_moe_image_t& result);
    void smart_resize(int height, int width, int& h_bar, int& w_bar, int factor, int min_pixels, int max_pixels);
    /// \brief resize, normalize and patch one image into pixel_values; sets its grid (in patches), or 0 on failure
    void preprocess_image(qwen4_moe_image_t& image, std::vector<bf16>& pixel_values);
    /// \brief load and preprocess one image into the payload (file path or base64); false if it failed
    bool add_image(const std::string& img, bool base64, qwen4_moe_image_payload_t& payload);

    /// \brief a text prompt on backend 'core', which keeps no prefix slots: when
    ///        the engine's history is not a prefix of `tokens` but the end of the
    ///        previous prompt is, go back to that checkpoint first
    /// \note A client that leaves the reply's reasoning out of the next turn
    ///       sends a history the engine never ran; without the checkpoint the
    ///       whole conversation is prefilled again.
    bool _core_insert(chat_meta_info_t& meta_info, std::vector<int>& tokens, std::function<bool()> is_cancelled);

    /// \brief decode with the DFlash2 drafter (qwen4-dflash2): 8-token blocks verified in one pass
    std::string _speculative_generate(chat_meta_info_t& meta_info, int length_limit, std::ostream& os,
                                      std::function<bool()> is_cancelled);

public:
    Qwen4(flm_rt::device* npu_device_inst);

    void load_model(std::string model_path, json model_inf, int default_context_length = -1, bool enable_preemption = false, const std::string& backend = "") override;
    bool insert(chat_meta_info_t& meta_info, lm_uniform_input_t& input, std::function<bool()> is_cancelled = [] { return false; }) override;
    std::string generate(chat_meta_info_t& meta_info, int length_limit, std::ostream& os, std::function<bool()> is_cancelled = [] { return false; }) override;
    std::string generate_with_prompt(chat_meta_info_t& meta_info, lm_uniform_input_t& input, int length_limit, std::ostream& os = std::cout) override;
    std::string apply_chat_template(nlohmann::ordered_json& messages, nlohmann::ordered_json tools = nlohmann::ordered_json::object(), bool continue_final_message = false) override;
    bool thinking_enabled() const override {
        return this->effort != "off";
    }
    bool supports_continue_final_message() const override {
        return true;
    }
    std::string show_profile() override;
    void clear_context() override;

    /// \brief enable_think / toggle_think / reasoning_effort and everything the base class handles
    /// \note reasoning_effort: "none" is off, "minimal" and "low" are low, "medium" and "high" are high,
    ///       "xhigh" and "max" are xhigh. Turning thinking on keeps an effort already set.
    bool configure_parameter(std::string parameter_name, const std::any& value) override {
        if (parameter_name == "enable_think") {
            try {
                const bool on = std::any_cast<bool>(value);
                if (!on)
                    this->effort = "off";
                else if (this->effort == "off")
                    this->effort = "high";
                return true;
            } catch (const std::bad_any_cast&) {
                return false;
            }
        }
        else if (parameter_name == "reasoning_effort") {
            try {
                const std::string e = std::any_cast<std::string>(value);
                if (e == "none" || e == "off")
                    this->effort = "off";
                else if (e == "minimal" || e == "low")
                    this->effort = "low";
                else if (e == "medium" || e == "high")
                    this->effort = "high";
                else if (e == "xhigh" || e == "max")
                    this->effort = "xhigh";
                else
                    header_print("WARNING", "Reasoning effort must be 'none', 'low', 'medium', 'high' or 'xhigh'!");
                return true;
            } catch (const std::bad_any_cast&) {
                return false;
            }
        }
        else if (parameter_name == "toggle_think") {
            this->effort = this->effort == "off" ? "high" : "off";
            return true;
        }
        else if (parameter_name == "img_pre_resize") {
            try {
                this->image_pre_resize = std::any_cast<int>(value);
                if (this->image_pre_resize < 0 || this->image_pre_resize > 8) this->image_pre_resize = 0;
                return true;
            } catch (const std::bad_any_cast&) {
                return false;
            }
        }
        return AutoModel::configure_parameter(parameter_name, value);
    }
};
