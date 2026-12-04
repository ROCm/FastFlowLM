/// \file modeling_minicpm_v.hpp
/// \brief MiniCPM_V class
/// \author FastFlowLM Team
/// \date 2026-10-02
/// \version 0.9.28
/// \note This is a header file for the MiniCPM_V class
/// \note MiniCPM-V-4.7-1B's text tower is config-identical to Qwen3.5-0.8B and
///       shares its tokenizer ids, so the chat flow follows Qwen3_5VL.
/// \note Images (S7b): each picture is sliced the way MiniCPMV4ImageProcessorPil
///       slices it -- a source view plus up to max_slice_nums slices -- and each
///       VIEW becomes one minicpm_v_image_t in the payload. The prompt's single
///       <|image_pad|> per picture is expanded to the processor's placeholder
///       (<image_id>N</image_id><image>pad..</image><slice>pad..</slice>..). See
///       modeling_minicpm_v_image.cpp. Audio is dropped with a warning; video is
///       not supported.
/// \note The oga-hipep backend (GPU) runs the same flow: OGA has no MiniCPM-V
///       image processor, so the pictures are preprocessed here all the same,
///       and each VIEW goes to the engine as one flm::oga::OgaImage of float16
///       pixels instead.

#pragma once
#include "AutoModel/automodel.hpp"
#include "image/image_reader.hpp"
#include "image_process_utils/imageproc.hpp"
#include "models/minicpm_v_4_7/flm/aie2p/minicpm_v_4_7_npu.hpp"
#include "image_process_utils/imageprocAVX512.hpp"
#include "oga/oga_vision.hpp"

#include <array>
#include <iostream>

/// \brief The image preprocessing the loaded engine takes.
struct minicpm_v_vision_geometry_t {
    unsigned int patch_size = 0;           ///< side of a patch in pixels (14)
    unsigned int temporal_patch_size = 1;  ///< always 1: MiniCPM has no temporal patching
    unsigned int max_slice_nums = 0;       ///< most slices one picture is cut into (9)
    unsigned int downsample = 0;           ///< patches one image token stands for (16, or 4)
    unsigned int scale_resolution = 448;   ///< side of the square whose area a view gets
    double rescale_factor = 0.0;           ///< 1/255; a double, as the processor multiplies by it
    std::array<float, 3> image_mean{};     ///< per channel
    std::array<float, 3> image_std{};      ///< per channel

    bool valid() const {
        return patch_size > 0 && temporal_patch_size > 0 && max_slice_nums > 0 && downsample > 0 &&
               scale_resolution > 0 && rescale_factor != 0.0 &&
               image_std[0] != 0.0f && image_std[1] != 0.0f && image_std[2] != 0.0f;
    }
};

/************              MiniCPM_V            **************/
class MiniCPM_V : public AutoModel {
private:

    bool enable_think = false;
    bool enable_tool = false;
    static constexpr int think_start_id = 248068;
    static constexpr int think_end_id = 248069;

    void setup_tokenizer(std::string model_path);

    // ---- images --------------------------------------------------------------
    /// \brief How one picture was sliced: what the prompt placeholder needs.
    struct image_layout {
        int views = 0;         ///< 1 + rows*cols
        int rows = 0, cols = 0;///< slice grid, 0 x 0 when unsliced
        int src_tokens = 0;    ///< LLM rows of the source view
        int slice_tokens = 0;  ///< LLM rows of each slice
        int tokens = 0;        ///< all image_token_id rows of the picture
        size_t values = 0;     ///< pixel values it adds: to _data__processed, or over its OgaImages
    };
    ImageReader image_reader_;
    /// \brief The preprocessing of the loaded engine; not valid() when it takes no pictures.
    minicpm_v_vision_geometry_t vision_geometry_;
    /// \brief Read vision_geometry_: the NPU engine's own parameters, or on oga-hipep the
    ///        package's config.json and preprocessor_config.json.
    void _load_vision_geometry();
    /// \brief Decode to uint8 CHW; false on failure.
    bool load_image(const std::string& source, bool base64, image_data_t& chw);
    /// \brief Slice, resize, normalise and patchify one picture.
    /// \param payload NPU: gets one minicpm_v_image_t per view and their bf16 pixels
    /// \param oga_views oga-hipep: gets one float16 OgaImage per view instead; nullptr on the NPU
    /// \param max_slice_nums > 0 caps the engine's slice count for this picture
    image_layout preprocess_image(const image_data_t& chw, minicpm_v_image_payload_t& payload,
                                  flm::oga::OgaVisionInput* oga_views, int max_slice_nums = 0);
    /// \brief The token sequence `<|image_pad|>` expands to for picture `index`.
    std::vector<int> image_placeholder(const image_layout& l, int index);

    /// \brief A request's prompt and pictures as the engine takes them
    struct rendered_prompt {
        std::vector<int> tokens;                  ///< the whole prompt, each picture's placeholder expanded
        std::vector<prompt_media_t> media;        ///< each picture's whole placeholder in `tokens`
        std::vector<uint64_t> image_hashes;       ///< the content of each VIEW, over the full payload
        std::vector<image_layout> layouts;        ///< one per picture, in prompt order
        minicpm_v_image_payload_t image_payload;  ///< the VIEWS, for the NPU engine
        flm::oga::OgaVisionInput oga_vision;      ///< the VIEWS, for the OGA engine
    };
    /// \brief Read the request's pictures, render the chat template and expand the placeholders
    /// \return false for a request that cannot run, with meta_info.error_message when it has one to give
    bool render_prompt(chat_meta_info_t& meta_info, lm_uniform_input_t& input, rendered_prompt& out);
    /// \brief Run the conversations `members` names, whose prompts have one length, as the rows of one batch
    /// \param prompts as render_prompt left them, the generation prompt included; the members' are used up
    void run_batch_rows(std::vector<chat_batch_turn_t>& turns, std::vector<rendered_prompt>& prompts,
                        const std::vector<size_t>& members, int length_limit, const std::function<bool()>& is_cancelled);

    /// \brief Clear the conversation and throw after a failed inference
    [[noreturn]] void fail_inference();

    std::string decode(chat_meta_info_t& meta_info, int length_limit, std::ostream& os, std::function<bool()> is_cancelled);

public:
    MiniCPM_V(flm_rt::device* npu_device_inst);

    void load_model(std::string model_path, json model_inf, int default_context_length = -1, bool enable_preemption = false, const std::string& backend = "") override;
    bool insert(chat_meta_info_t& meta_info, lm_uniform_input_t& input, std::function<bool()> is_cancelled = [] { return false; }) override;
    std::string generate(chat_meta_info_t& meta_info, int length_limit, std::ostream& os, std::function<bool()> is_cancelled = [] { return false; }) override;
    /// \note On oga-hipep only: the NPU engine runs one conversation.
    size_t batch_rows() const override;
    /// \note Conversations whose prompts have one length run as the rows of one batch, at most batch_rows() of them;
    ///       the rest run in batches of their own, one after the other.
    void generate_batch(std::vector<chat_batch_turn_t>& turns, int length_limit, std::function<bool()> is_cancelled = [] { return false; }) override;
    std::string generate_with_prompt(chat_meta_info_t& meta_info, lm_uniform_input_t& input, int length_limit, std::ostream& os = std::cout) override;
    std::string apply_chat_template(nlohmann::ordered_json& messages, nlohmann::ordered_json tools = nlohmann::ordered_json::object(), bool continue_final_message = false) override;

    bool thinking_enabled() const override {
        return this->enable_think;
    }
    bool supports_continue_final_message() const override {
        return true;
    }
    bool tools_enabled() const override {
        return this->enable_tool;
    }

    /// \brief Configure a parameter with type-erased value
	/// \param parameter_name the name of the parameter
	/// \param value the value to set (can be any type)
	/// \return true if the parameter was configured successfully, false otherwise
	bool configure_parameter(std::string parameter_name, const std::any& value) override{
        if (parameter_name == "enable_think") {
            try {
                this->enable_think = std::any_cast<bool>(value);
                return true;
            } catch (const std::bad_any_cast&) {
                return false;
            }
        }
        else if (parameter_name == "reasoning_effort") {
            std::string reasoning_effort;
            try {
                reasoning_effort = std::any_cast<std::string>(value);
                if (reasoning_effort == "high" || reasoning_effort == "medium" || reasoning_effort == "low")
                    this->enable_think = true;
                else if (reasoning_effort == "none")
                    this->enable_think = false;
                else
                    header_print("WARNING", "Reasoning effort must be 'none', 'low', 'medium' or 'high'!");
                return true;
            } catch (const std::bad_any_cast&) {
                return false;
            }
        }
        else if (parameter_name == "toggle_think") {
            this->enable_think = !this->enable_think;
            return true;
        }
		return AutoModel::configure_parameter(parameter_name, value);
	}
};
