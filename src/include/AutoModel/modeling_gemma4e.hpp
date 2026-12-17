/// \file Gemma4e.hpp
/// \brief Gemma4e class
/// \author FastFlowLM Team
/// \date 2025-09-03
/// \version 0.9.24
/// \note This is a source file for the Gemma4e class

#pragma once
#include "AutoModel/automodel.hpp"
#include "metrices.hpp"
#include "models/gemma4e/gemma4e_payload.hpp"
#include "models/gemma4e/flm/aie2p/gemma4e_npu.hpp"


#include "typedef.hpp"
#include "image/image_reader.hpp"
#include "audio/audio_reader.hpp"
#include "image_process_utils/imageproc.hpp"
#include "image_process_utils/imageprocAVX512.hpp"
#include "tensor_utils/q4_npu_eXpress.hpp"
#include "base64.hpp"
#include <filesystem>
#include <fstream>
#include <iostream>

/************              Qwen3VL_4b            **************/
/// \brief Engine constants the Gemma4e wrapper needs from its backing engine.
/// \note  gemma4e_npu and gemma4e_flash are unrelated sibling types (both derive
///        straight from causal_lm), so the wrapper cannot downcast to one concrete
///        engine. Each subclass reads these through its own engine_config()
///        override instead. Field names mirror the engine members exactly.
struct gemma4e_engine_config_t {
    unsigned int GEMMA4E_VISION_PATCH_SIZE;
    unsigned int GEMMA4E_POOLING_KERNEL_SIZE;
    float        GEMMA4E_VISION_RESCALE_FACTOR;
    float        GEMMA4E_VISION_IMAGE_MEAN;
    float        GEMMA4E_VISION_IMAGE_STD;
    int          Gemma4E_Audio_resample_rate;
    unsigned int Gemma4E_Audio_conv2d_kernel_size;
    unsigned int Gemma4E_Audio_conv2d_Stride;
    unsigned int Gemma4e_Audio_conv2d_Padding;
};

/// Reads the shared set of engine constants off a concrete engine type.
/// gemma4e_npu, gemma4e_flash and gemma4e_dflash are unrelated types that happen to expose the
/// same member names, so this is templated rather than taking a common base.
template <typename EngineT>
inline gemma4e_engine_config_t read_gemma4e_engine_config(causal_lm* engine) {
    EngineT* e = dynamic_cast<EngineT*>(engine);
    if (e == nullptr) {
        // Reachable in Release with the core engine, which has no vision or
        // audio path.
        throw std::runtime_error(
            "engine_config() was called on a Gemma4e wrapper whose engine is "
            "not the expected type -- the vision and audio paths are not "
            "available on this backend (core runs text only)");
    }
    return gemma4e_engine_config_t{
        e->GEMMA4E_VISION_PATCH_SIZE,
        e->GEMMA4E_POOLING_KERNEL_SIZE,
        e->GEMMA4E_VISION_RESCALE_FACTOR,
        e->GEMMA4E_VISION_IMAGE_MEAN,
        e->GEMMA4E_VISION_IMAGE_STD,
        e->Gemma4E_Audio_resample_rate,
        e->Gemma4E_Audio_conv2d_kernel_size,
        e->Gemma4E_Audio_conv2d_Stride,
        e->Gemma4e_Audio_conv2d_Padding,
    };
}


class Gemma4e : public AutoModel {
private:
    // some model specific template variables
    static constexpr int boi_token_id = 255999; // begin of image token id
    static constexpr int image_token_id = 258880; // image token id
    static constexpr int eoi_token_id = 258882; // end of image token id

    static constexpr int boa_token_id = 256000; // begin of audio token id
    static constexpr int audio_token_id = 258881; // audio token id
    static constexpr int eoa_token_id = 258883; // end of audio token id

    static constexpr int think_start_id = 100;
    static constexpr int think_end_id = 101;


    bool enable_think = false;
    bool enable_tool = false;
    // the catalog entry's "vlm", "asr", and "lora" flags: a text-only entry's engine has no vision or audio tower
    bool native_tool_images = false;
    bool accepts_images = false;
    bool accepts_audio = false;
    bool accepts_lora = false;
    void setup_tokenizer(std::string model_path);
    
    // Image processing functionality
    ImageReader image_reader_;
    gemma4e_image_t load_image(const std::string& filename);
    gemma4e_image_t load_image_base64(const std::string& base64_string);

    // Audio processing functionality
    AudioReader audio_reader_;
    audio_data_t load_audio(const std::string &filename, int resample_rate, MonoDownmixMode downmix = MonoDownmixMode::NONE);
    audio_data_t load_audio_base64(const std::string &base64_str, int resample_rate, MonoDownmixMode downmix);
    std::vector<audio_data_t> clip_audio_length(audio_data_t& audio, double max_duration_second);
    void extract_spectrogram(std::vector<audio_data_t>& audio_inputs, gemma4e_audio_payload_t& audio_payload);

    /// \brief Keep what the engine ran when the prompt goes on from its last reply
    /// \note The template renders a past reply without the thought channel the
    ///       engine ran with it (an empty one when thinking is off), so the prompt
    ///       leaves the engine's history right after that reply's header. When the
    ///       prompt's copy of the reply is the one the engine generated, the prompt
    ///       is rewritten to the engine's history plus what follows the reply. A
    ///       later turn renders the earlier replies as this prompt does, so it is
    ///       matched against this prompt (continued_prompt_) and continues too.
    ///       The template leaves the thought of earlier replies out, so a reply
    ///       with a thought, or cut inside its thought channel, is not continued:
    ///       that turn runs as rendered.
    /// \param rendered gets the prompt as rendered when `tokens` is rewritten
    /// \return whether `tokens` now continues token_history
    bool _continue_verbatim(std::vector<int>& tokens, std::optional<int> requested_max_new_tokens,
                            std::vector<int>& rendered);

    /// \brief the last prompt _continue_verbatim rewrote, while the engine's history goes on from it
    struct {
        std::vector<int> rendered;  ///< as the template rendered it
        std::vector<int> ran;       ///< as the engine ran it
    } continued_prompt_;

protected:
    // Nemotron-3.5-Bolt chat-template switch (spoken-style system instruction); stock Gemma4 templates ignore it. Protected so a test can read it.
    bool conversational_mode = false;
    /// Protected so Gemma4e_Flash can lower the default; see its constructor.
    int image_softtoken_budget = 280; // set a default value

    /// Max number of max_support_audio_length_seconds chunks kept per audio input.
    /// -1 keeps every chunk, i.e. the whole clip. Gemma4e_Flash sets it to 1 so a
    /// long clip is cut off after the first 30 s instead of overrunning its context.
    int max_audio_chunks = -1;
private:

    int debug_count= 0;

    
    void preprocess_image(
      gemma4e_image_t &image,
      std::pair<int, int> & patch_element_per_patch,
      uint32_t & valid_patch_size, // the unpadded size per image
      std::vector<bf16> &pixel_values,
      std::vector<int> &image_grid_pairs, // [num_of_position_id][x, y]      
      uint32_t &num_soft_tokens
    );


    std::vector<uint8_t>  aspect_ratio_preserving_resize( 
        gemma4e_image_t& image,
        int patch_size,
        int max_patches,
        int pooling_kernel_size
    );





protected:
    /// \brief Reads the engine constants the wrapper needs.
    /// \note  Overridden by Gemma4e_Flash to read them off the flash engine.
    virtual gemma4e_engine_config_t engine_config() const;

    /// \brief the saved-state table of the engine behind this wrapper (nullptr: the context cache stays off)
    virtual const flm_state_api* engine_state_api() const;

    /// \brief tokens at the end of the rendered prompt that insert() leaves out and generate() feeds itself
    /// \note  0 here: the E2B/E4B template ends the prompt with the reply's header, which is how the next turn
    ///        renders it, so the whole prompt is prefilled and saved. A template that closes the prompt with an
    ///        empty thought channel (thinking off) overrides this, so that a prefix snapshot of the prompt is
    ///        also a prefix of the next turn (Gemma4_Moe, as Gemma4_12B does).
    virtual size_t _prompt_tail_trim(const chat_meta_info_t& meta_info, const std::vector<int>& tokens) {
        (void)meta_info;
        (void)tokens;
        return 0;
    }

    /// \brief Clear wrapper-owned conversation and prefix-cache state after a LoRA weight change.
    virtual void _reset_lora_context();

    /// \brief the DFlash speculative decode loop (sample-and-compare, D11), shared by Gemma4e_DFlash and Gemma4e_DFlash_Flash.
    /// \tparam Engine gemma4e_dflash or gemma4e_dflash_flash (same speculation API, unrelated types)
    /// \param  single_turn the flash contract: no checkpoint at the end (the pinned system prefix owns the only one) and no
    ///         KV row for the stop token (the next request restarts from the pin); the plain DFlash tag keeps both.
    /// \note   defined in modeling_gemma4e_dflash.cpp, the only place it is instantiated
    template <class Engine>
    std::string _speculative_loop(Engine* engine, chat_meta_info_t& meta_info, int length_limit, std::ostream& os,
                                  std::function<bool()> is_cancelled, bool single_turn);

    /// \note Gemma4e and Gemma4e_Flash share this whole wrapper -- weights,
    ///       tokenizer, sampler, chat template -- and differ only in the engine
    ///       behind it. Which one to build is no longer decided here: the two
    ///       are separate families in the catalog ("gemma4e" and
    ///       "gemma4e-flash") and each registers its own backend, so the
    ///       registry picks the engine. See AutoModel/builtin_backends.cpp.

public:
    Gemma4e(flm_rt::device* npu_device_inst);

    void load_model(std::string model_path, json model_inf, int default_context_length = -1, bool enable_preemption = false, const std::string& backend = "") override;
    bool insert(chat_meta_info_t& meta_info, lm_uniform_input_t& input, std::function<bool()> is_cancelled = [] { return false; }) override;
    std::string generate(chat_meta_info_t& meta_info, int length_limit, std::ostream& os, std::function<bool()> is_cancelled = [] { return false; }) override;
    std::string generate_with_prompt(chat_meta_info_t& meta_info, lm_uniform_input_t& input, int length_limit, std::ostream& os = std::cout) override;
    std::string apply_chat_template(nlohmann::ordered_json& messages, nlohmann::ordered_json tools = nlohmann::ordered_json::object(), bool continue_final_message = false) override;
    bool supports_continue_final_message() const override { return true; }
    chat_template_type_t get_chat_template_type() {
        return chat_template_type_t::gemma4;
    }
    bool check_using_checkpint() {
		return this->enable_think;
	}
    bool thinking_enabled() const override {
        return this->enable_think;
    }


    /// \brief request settings the model loaded with (see AutoModel::save_request_settings)
    bool loaded_conversational_mode = false;
    int loaded_image_softtoken_budget = 280;
    void save_model_request_settings() override {
        loaded_conversational_mode = this->conversational_mode;
        loaded_image_softtoken_budget = this->image_softtoken_budget;
    }
    void restore_model_request_settings() override {
        this->conversational_mode = loaded_conversational_mode;
        this->image_softtoken_budget = loaded_image_softtoken_budget;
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
        else if (parameter_name == "conversational_mode") {
            try {
                this->conversational_mode = std::any_cast<bool>(value);
                return true;
            } catch (const std::bad_any_cast&) {
                return false;
            }
        }
        else if (parameter_name == "system_prompt") {
            try {
                this->user_system_prompt = std::any_cast<std::string>(value);
                this->extra_context["user_system_prompt"] = this->user_system_prompt;
                return true;
            } catch (const std::bad_any_cast&) {
                return false;
            }
        }
        else if (parameter_name == "image_max_tokens") {
            try {
                this->image_softtoken_budget = std::any_cast<int>(value);
                
                if(image_softtoken_budget != 70 && image_softtoken_budget != 140 &&
                    image_softtoken_budget != 280 && image_softtoken_budget != 560 && image_softtoken_budget != 1120) {
                    header_print("WARNING", "Invalid image budget value: " << image_softtoken_budget << ". Supported values are 70, 140, 280, 560, 1120. Using 280...");
                    this->image_softtoken_budget = 280;
                }
                return true;
            } catch (const std::bad_any_cast&) {
                return false;
            }            
        }

		return false;
	}

    bool supports_lora() const override;
    bool supports_resident_lora() const override;
    void load_lora_adapter(const std::string& path) override;
    void register_lora_adapter(const std::string& id, const std::string& path) override;
    bool select_lora_adapter(const std::string& id) override;
    std::string active_lora_adapter() const override;
    std::vector<resident_lora_info> resident_lora_adapters() const override;
};


/************              Gemma4e_Flash            **************/
/// Same checkpoint and same wrapper as Gemma4e, backed by the gemma4e_flash
/// engine. gemma4e_flash is currently a byte-for-byte copy of gemma4e_npu and
/// is the engine being tuned for short input prompts; Gemma4e stays the
/// general-purpose path.
///
/// Logically single-turn: every insert() starts from a clean kv state. The one
/// exception is the system prompt — if the request carries one, insert() pins
/// its shared prefix with a KV-cache checkpoint on the first occurrence, then
/// rewinds to that checkpoint on subsequent requests that carry the same system
/// text.
class Gemma4e_Flash : public Gemma4e {
private:
    /// \brief system text the current checkpoint was built from, empty when none
    std::string pinned_system_text;

    /// \brief token history at the time of the checkpoint
    std::vector<int> system_his;

    /// \brief number of tokens covered by the checkpoint, 0 when nothing is pinned
    int system_tokens = 0;

    /// \brief prefill the system prefix of `system_text` and checkpoint it
    /// \return number of tokens pinned, 0 if the prefix could not be isolated
    int _pin_system_prefix(const std::string& system_text);

    /// \brief Drop everything the previous turn left behind, back to the pin.
    void _reset_turn();

    /// \brief forget the pin, so the next request with a system prompt pins it again
    /// \note  Leaves the engine alone: callers clear it themselves.
    void _forget_pin();

protected:
    gemma4e_engine_config_t engine_config() const override;
    void _reset_lora_context() override;

public:
    Gemma4e_Flash(flm_rt::device* npu_device_inst) : Gemma4e(npu_device_inst) {
        // Flash targets short prompts, so it defaults to the smallest supported
        // image budget instead of the 280 Gemma4e uses. Still overridable via
        // the "image_max_tokens" setting, same as the base wrapper.
        this->image_softtoken_budget = 70;
        // Flash's context is short, so keep only the first 30 s chunk of any audio.
        this->max_audio_chunks = 1;
        this->single_turn = true;
    }

    bool insert(chat_meta_info_t& meta_info, lm_uniform_input_t& input, std::function<bool()> is_cancelled = [] { return false; }) override;
    std::string generate(chat_meta_info_t& meta_info, int length_limit, std::ostream& os, std::function<bool()> is_cancelled = [] { return false; }) override;
    std::string generate_with_prompt(chat_meta_info_t& meta_info, lm_uniform_input_t& input, int length_limit, std::ostream& os = std::cout) override;

    /// \brief Clear the context, the pinned system prefix included
    /// \note  The engine zeroes its KV cache but keeps the checkpoint, so a pin
    ///        kept past this would restore zeroed rows on the next request. This
    ///        also covers _shared_insert clearing a prompt that diverges from
    ///        the pinned tokens: it prefills from row 0, over the pinned rows.
    void clear_context() override;

    /// \brief Apply the chat template without tools — gemma4e_flash does not
    ///        support tool calling, so the tools argument is always dropped.
    std::string apply_chat_template(nlohmann::ordered_json& messages, nlohmann::ordered_json tools = nlohmann::ordered_json::object(), bool continue_final_message = false) override {
        nlohmann::ordered_json no_tools = nlohmann::ordered_json::object();
        return Gemma4e::apply_chat_template(messages, no_tools, continue_final_message);
    }

    /// \brief The template above drops the tools: no tool grammar, and a forced call is refused
    ///        rather than made up for a tool the model never saw.
    bool tools_enabled() const override { return false; }

    /// \brief Single-turn (every insert() starts over), so the server rejects
    ///        continue_final_message for it; Gemma4e's true is not inherited.
    bool supports_continue_final_message() const override { return false; }
};


/************              Gemma4e_DFlash            **************/
/// Same checkpoint and wrapper as Gemma4e (nemotron3.5-bolt), backed by the gemma4e_dflash engine: DFlash
/// speculative decoding with a draft package read from the model's draft_model_path (see model_list base_model).
class Gemma4e_DFlash : public Gemma4e {
protected:
    gemma4e_engine_config_t engine_config() const override;
    const flm_state_api* engine_state_api() const override;

public:
    Gemma4e_DFlash(flm_rt::device* npu_device_inst) : Gemma4e(npu_device_inst) {}

    void load_model(std::string model_path, json model_info, int default_context_length = -1, bool enable_preemption = false, const std::string& backend = "") override;
    std::string generate(chat_meta_info_t& meta_info, int length_limit, std::ostream& os, std::function<bool()> is_cancelled = [] { return false; }) override;
    std::string generate_with_prompt(chat_meta_info_t& meta_info, lm_uniform_input_t& input, int length_limit, std::ostream& os = std::cout) override;
    void clear_context() override;
    std::string show_profile() override;
};


/************              Gemma4e_DFlash_Flash            **************/
/// Single-turn flash serving (Gemma4e_Flash: pinned system prefix, no tools, no continue_final_message) with DFlash
/// speculative decoding, backed by the gemma4e_dflash_flash engine: the gemma4e_flash prefill plus the DFlash draft/verify.
/// Weights are the nemotron3.5-bolt:e4b package, the draft comes from draft_model_path (see model_list base_model).
class Gemma4e_DFlash_Flash : public Gemma4e_Flash {
protected:
    gemma4e_engine_config_t engine_config() const override;
    /// \brief nullptr: the pinned system prefix (checkpoint/restore) owns the KV, the multi-slot prefix cache stays off
    const flm_state_api* engine_state_api() const override;

public:
    Gemma4e_DFlash_Flash(flm_rt::device* npu_device_inst) : Gemma4e_Flash(npu_device_inst) {}

    void load_model(std::string model_path, json model_info, int default_context_length = -1, bool enable_preemption = false, const std::string& backend = "") override;
    std::string generate(chat_meta_info_t& meta_info, int length_limit, std::ostream& os, std::function<bool()> is_cancelled = [] { return false; }) override;
    std::string generate_with_prompt(chat_meta_info_t& meta_info, lm_uniform_input_t& input, int length_limit, std::ostream& os = std::cout) override;
    void clear_context() override;
    std::string show_profile() override;
};
