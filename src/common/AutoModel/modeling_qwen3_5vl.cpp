/// \file deepseek.cpp
/// \brief deepseek class
/// \author FastFlowLM Team
/// \date 2025-09-01
/// \version 0.9.24
/// \note This is a source file for the deepseek class


#include "AutoModel/modeling_qwen3_5vl.hpp"
#include "metrices.hpp"
#include "models/qwen3_5vl/flm/aie2p/qwen3_5vl_npu.hpp"
#include "oga/oga_vision.hpp"

#include <algorithm>
#include <cassert>
#include <cctype>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <stdexcept>
#if defined(__GLIBC__)
#include <malloc.h>
#endif

namespace {

/// Hand the heap's free memory back to the OS once a speculative reply is done.
///
/// Each verify step rebuilds the attention instruction streams for its position, and the commit job runs on
/// worker threads; glibc keeps the freed chunks in each thread's arena, so a server that decodes ever longer
/// contexts holds more and more free heap (measured: +724 MB anonymous over 60 requests up to 3k tokens, +22 MB
/// when the same requests run again). Trimming after the reply keeps RSS at what is live. FLM_HEAP_TRIM_LOG=1
/// prints the time it takes.
void release_idle_heap() {
#if defined(__GLIBC__)
    const auto t0 = std::chrono::steady_clock::now();
    malloc_trim(0);
    if (std::getenv("FLM_HEAP_TRIM_LOG")) {
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        header_print("FLM", "heap trim took " << ms << " ms");
    }
#endif
}

}  // namespace


/************              Qwen3_5VL family            **************/
Qwen3_5VL::Qwen3_5VL(flm_rt::device* npu_device_inst) : AutoModel(npu_device_inst, "Qwen3_5VL") {}

std::unique_ptr<AutoModel> Qwen3_5VL::make_prompt_renderer() const {
    if (!chat_tmpl) return {};
    auto host = std::make_unique<Qwen3_5VL>(nullptr);
    host->current_model = current_model;
    host->chat_tmpl = std::make_unique<minja::chat_template>(
        chat_tmpl->source(), chat_tmpl->bos_token(), chat_tmpl->eos_token());
    host->extra_context = extra_context;
    host->user_system_prompt = user_system_prompt;
    host->enable_think = enable_think;
    host->enable_tool = enable_tool;
    host->qwen4_template_ = qwen4_template_;
    host->qwen4_reasoning_effort_ = qwen4_reasoning_effort_;
    return host;
}

bool Qwen3_5VL::validate_text_prompt_tokens(const std::vector<int>& tokens) const {
    constexpr int image_soft_token_id = 248056;
    return std::find(tokens.begin(), tokens.end(), image_soft_token_id) == tokens.end();
}

void Qwen3_5VL::load_model(std::string model_path, json model_info, int default_context_length, bool enable_preemption, const std::string& backend) {
    this->_shared_load_backend(model_path, model_info, default_context_length, enable_preemption, backend);
    this->qwen4_template_ = this->lm_config->get<std::string>("model_type", "") == "qwen4_moe";
    this->_load_vision_geometry();
    this->setup_tokenizer(model_path);
    // The engine cuts a speculative block after its first stop token, so it needs the list is_eos() tests: a token
    // committed past the stop would be a cache row that token_history does not describe.
    if (auto* engine = dynamic_cast<qwen3_5vl_npu*>(this->lm_engine)) engine->set_stop_tokens(this->eos_token_ids);
    this->sampler.reset();

    // The catalog's "tools" flag decides; without it, the size does (the 0.8B is too small). A draft package's
    // size is the drafter's, which says nothing about the model.
    const auto shown = model_info.find("tools");
    this->enable_tool = (shown != model_info.end() && shown->is_boolean())
        ? shown->get<bool>()
        : model_info["size"] > 800000000;

    sampler_config config;
    config.top_k = 20;
    config.top_p = 0.8;
    config.min_p = 0.0;
    config.temperature = 0.7;
    config.rep_penalty = 1.0;
    config.freq_penalty = 0.0f;
    config.pre_penalty = 1.5f;  // Qwen model card: presence_penalty 1.5 (subtracted, 0 = neutral)

    this->set_sampler(config);
    for (size_t i = 0; i < PROFILER_TYPE_NUM; i++) {
        this->profiler_list[i].reset();
    }
    this->_attach_prefix_cache();
}

void Qwen3_5VL::setup_tokenizer(std::string model_path) {
    auto tokenizer_config = this->_shared_setup_tokenizer(model_path);
}

std::string Qwen3_5VL::apply_chat_template(nlohmann::ordered_json& messages, nlohmann::ordered_json tools, bool continue_final_message) {
    minja::chat_template_inputs inputs;
    inputs.messages = messages;
    inputs.extra_context = this->extra_context;
    inputs.extra_context["enable_thinking"] = this->enable_think;
    if (this->qwen4_template_) {
        inputs.extra_context["reasoning_effort"] = this->enable_think ? this->qwen4_reasoning_effort_ : "off";
    }
    if (!tools.empty() && this->enable_tool)
        inputs.tools = tools;
    return this->_render_chat_template(inputs, continue_final_message);
}


/************              prefix slots            **************/
namespace {
constexpr int kImageSoftTokenId = 248056;
constexpr int kImEndId = 248046;

/// \brief the images a request carries, in either input form
/// \note The CLI passes images in input.images; the REST API puts them in the
///       "images" arrays of its messages. insert() reads no audio, so audios
///       are not counted here.
std::size_t count_images(const lm_uniform_input_t& input) {
    std::size_t count = input.images.size();
    for (const auto& item : input.messages) {
        if (item.contains("images") && item["images"].is_array()) count += item["images"].size();
    }
    return count;
}

std::string trim_left(const std::string& text) {
    const auto first = std::find_if(text.begin(), text.end(), [](unsigned char c) { return !std::isspace(c); });
    return std::string(first, text.end());
}

std::string trim_right(const std::string& text) {
    const auto last = std::find_if(text.rbegin(), text.rend(), [](unsigned char c) { return !std::isspace(c); });
    return std::string(text.begin(), last.base());
}

/// \brief the soft tokens one image expands into: one per merge x merge block of patches
/// \note _build_tokens expands with it and insert() describes the images with it, so the two cannot disagree
size_t image_soft_tokens(const qwen3_5vl_image_t& image, unsigned int merge_size) {
    return static_cast<size_t>(image.grid_h) * static_cast<size_t>(image.grid_w) / (static_cast<size_t>(merge_size) * merge_size);
}
} // namespace

void Qwen3_5VL::_attach_prefix_cache() {
    // OGA has no native prefix-slot state API; keep the existing path for other backends.
    const flm_state_api* api = this->backend_id() == flm::backend::kOgaHipepBackendId
        ? nullptr : qwen3_5vl_state_api(this->lm_engine);
    this->_prefix_attach(this->lm_engine, api, kImageSoftTokenId);
}

void Qwen3_5VL::_load_vision_geometry() {
    this->vision_geometry = {};
    // the NPU and the Flash engine share no base with these fields, so each is read by its own type
    const auto read = [this](const auto& e) {
        this->vision_geometry = {e.QWEN3_5_PATCH_SIZE, e.QWEN3_5_MERGE_SIZE, e.QWEN3_5_TEMPORAL_PATCH_SIZE,
                                 e.QWEN3_5_SHORTEST_EDGE, e.QWEN3_5_LONGEST_EDGE,
                                 e.QWEN3_5_VISION_RESCALE_FACTOR, e.QWEN3_5_VISION_RESCALE_IMAGE_MEAN,
                                 e.QWEN3_5_VISION_RESCALE_IMAGE_STD};
    };
    if (const auto* npu = dynamic_cast<const qwen3_5vl_npu*>(this->lm_engine)) {
        read(*npu);
        return;
    }
    if (this->backend_id() != flm::backend::kOgaHipepBackendId || !this->lm_config) return;
    // An OGA package states its preprocessing as the transforms of OGA's own image processor.
    const nlohmann::json& processor = this->lm_config->sub("processor_config");
    if (processor.empty()) return;
    qwen3_5vl_vision_geometry_t geometry;
    try {
        for (const auto& transform : processor.at("processor").at("transforms")) {
            const auto& operation = transform.at("operation");
            const std::string type = operation.value("type", std::string());
            const nlohmann::json attrs = operation.value("attrs", nlohmann::json::object());
            if (type == "Resize") {
                geometry.min_pixels = attrs.value("min_pixels", 0u);
                geometry.max_pixels = attrs.value("max_pixels", 0u);
            } else if (type == "Rescale") {
                geometry.rescale_factor = attrs.value("rescale_factor", 0.0f);
            } else if (type == "Normalize") {
                const auto mean = attrs.value("mean", std::vector<float>{});
                const auto deviation = attrs.value("std", std::vector<float>{});
                // the normalization takes one mean and one deviation for all three channels
                const auto uniform = [](const std::vector<float>& values) {
                    return !values.empty() &&
                           std::all_of(values.begin(), values.end(), [&](float v) { return v == values.front(); });
                };
                if (!uniform(mean) || !uniform(deviation))
                    throw std::runtime_error("Normalize has a different mean or std per channel");
                geometry.image_mean = mean.front();
                geometry.image_std = deviation.front();
            } else if (type == "PatchImage") {
                geometry.patch_size = attrs.value("patch_size", 0u);
                geometry.temporal_patch_size = attrs.value("temporal_patch_size", 0u);
                geometry.merge_size = attrs.value("merge_size", 0u);
            }
        }
    } catch (const std::exception& e) {
        header_print("WARNING", "processor_config.json: " << e.what() << "; image input is off");
        return;
    }
    if (!geometry.valid() || geometry.rescale_factor == 0.0f || geometry.image_std == 0.0f) {
        header_print("WARNING", "processor_config.json does not state the image preprocessing; image input is off");
        return;
    }
    this->vision_geometry = geometry;
}

bool Qwen3_5VL::_continue_verbatim(std::vector<int>& tokens, std::optional<int> requested_max_new_tokens,
                                   std::vector<int>& rendered) {
    const std::vector<int>& ran = this->token_history;
    const std::vector<int>& held = this->checkpoint_his;
    const size_t cp = held.size();
    const std::vector<int>& held_as_rendered = this->checkpoint_prompt_.empty() ? held : this->checkpoint_prompt_;
    if (cp == 0 || ran.size() <= cp || tokens.size() <= held_as_rendered.size() ||
        static_cast<size_t>(this->lm_engine->get_current_context_length()) != ran.size() ||
        !std::equal(held.begin(), held.end(), ran.begin()) ||
        !std::equal(held_as_rendered.begin(), held_as_rendered.end(), tokens.begin())) {
        return false;
    }
    // A reply opens with its reasoning block, which the template leaves out of earlier turns: a reply
    // with reasoning, or cut inside that block, runs as rendered instead.
    const auto reply = ran.begin() + cp;
    if (*reply == this->think_start_id) {
        const auto think_close = std::find(reply, ran.end(), this->think_end_id);
        if (think_close == ran.end() ||
            !trim_right(trim_left(this->tokenizer->decode(std::vector<int>(reply + 1, think_close)))).empty()) {
            return false;
        }
    }
    // the history the engine holds at the checkpoint, then the rest of the prompt
    std::vector<int> prompt(held);
    prompt.insert(prompt.end(), tokens.begin() + held_as_rendered.size(), tokens.end());
    // the prompt's copy of the last reply ends at the first <|im_end|> after the checkpoint
    const auto reply_end = std::find(prompt.begin() + cp, prompt.end(), kImEndId);
    if (reply_end == prompt.end()) return false;
    // A reply's content follows its reasoning block; a reply cut inside that block has none.
    const auto content = [&](std::vector<int>::const_iterator begin, std::vector<int>::const_iterator end) {
        const auto close = std::find(std::make_reverse_iterator(end), std::make_reverse_iterator(begin), this->think_end_id);
        if (close.base() != begin) return this->tokenizer->decode(std::vector<int>(close.base(), end));
        if (begin != end && *begin == this->think_start_id) return std::string();
        return this->tokenizer->decode(std::vector<int>(begin, end));
    };
    const std::string generated = trim_left(content(ran.begin() + cp, ran.end()));
    const std::string sent = trim_right(trim_left(content(prompt.begin() + cp, reply_end)));
    std::vector<int> continued(ran);
    if (trim_right(generated) != sent) {
        // A reply cut at the length limit lacks its last sampled token, which the client did get.
        if (generated.empty() || sent.size() <= generated.size() || sent.compare(0, generated.size(), generated) != 0) {
            return false;
        }
        const std::vector<int> rest = this->tokenizer->encode(sent.substr(generated.size()));
        continued.insert(continued.end(), rest.begin(), rest.end());
    }
    continued.insert(continued.end(), reply_end, prompt.end());
    // The history keeps the empty reasoning blocks the rendered prompt leaves out, so it can be the longer one.
    try {
        this->_shared_validate_capacity(continued.size(), requested_max_new_tokens);
    } catch (const ModelRequestError&) {
        return false;
    }
    header_print("FLM", "Continuing the " << ran.size() << " tokens the engine ran, last reply included");
    rendered = std::move(tokens);
    tokens = std::move(continued);
    return true;
}

bool Qwen3_5VL::_build_tokens(chat_meta_info_t& meta_info, lm_uniform_input_t& input, qwen3_5vl_image_payload_t& image_payload, std::vector<int>& tokens) {
    // Refuse images before any image work: an engine without image
    // preprocessing runs no vision model.
    const size_t requested_images = count_images(input);
    if (requested_images > 0 && !this->vision_geometry.valid()) {
        // A ModelRequestError, not invalid_argument: the handlers turn only the
        // former into an HTTP 400, and the latter would come back as a 200 body.
        throw ModelRequestError(400, false,
            "the loaded backend '" + this->backend_id() + "' does not accept image input",
            "invalid_request_error");
    }
    const bool oga = this->backend_id() == flm::backend::kOgaHipepBackendId;
    // Each image is sized on its own, by --img-pre-resize and the model's max_pixels, so an
    // image keeps its tokens when another one joins the conversation.
    const unsigned max_pixels = this->vision_geometry.max_pixels;
    // Without a shared budget, a prompt of many large images would be preprocessed whole before
    // the context check refuses it, and preprocess_image counts their pixel values in 32 bits.
    // On OGA, refuse once the images alone pass the context.
    std::size_t image_tokens = 0;
    std::size_t counted_images = 0;
    const auto count_image_tokens = [&](const qwen3_5vl_image_t& image) {
        if (!oga) return;
        const std::size_t merge = this->vision_geometry.merge_size;
        image_tokens += static_cast<std::size_t>(image.grid_h) * image.grid_w / (merge * merge);
        ++counted_images;
        const std::size_t cap = this->decode_cap();
        if (image_tokens >= cap)
            throw ModelRequestError(400, false,
                "Request exceeds the " + std::to_string(cap) + "-token limit of backend '" + this->backend_id() +
                "': the first " + std::to_string(counted_images) + " image(s) alone have " +
                std::to_string(image_tokens) + " image tokens");
    };

    // preprocess
    constexpr int image_soft_token_id = 248056;
    this->profiler_list[TKOEN_ENCODE_TIME].start();
    std::string templated_text;
    if (input.messages.empty() && input.prompt.empty()) {
        header_print("WARNING", "No messages or prompt provided");
        return false;
    }

    constexpr bool DEBUG_IMAGE_PREPROCESS = false;
    image_payload.num_images = 0;
    if (input.images.size() > 0) {


        // header_print("info", "Processing images...");
        
        // time_utils::time_point preprocess_start = time_utils::now();
        for(const auto& img_str : input.images){
            qwen3_5vl_image_t image = this->load_image(img_str);
            if (image.width <= 0 || image.height <= 0) {
                header_print("ERROR", "Skipping image that failed to load: " << img_str);
                continue;
            }

            preprocess_image(image, image_payload._data__processed, max_pixels);
            if (image.grid_h <= 0 || image.grid_w <= 0) {
                header_print("ERROR", "Skipping image that failed to preprocess: " << img_str);
                continue;
            }
            count_image_tokens(image);
            // Push the image AFTER preprocessing so grid_h and grid_w are set
            image_payload.images.push_back(image);
            image_payload.num_images++;
        }
    }
    if (!input.messages.empty()) { // already a formated messages, usually from REST API
        json qwenvl_message = json::array();
        int total_images = 0;
        for (const auto& item : input.messages) {
            if (!item.contains("images")) {
                qwenvl_message.push_back(item);
                continue;
            }

            json newContent = json::array();
            std::vector<json> prepared_images;
            for (const auto& img : item["images"]) {
                const std::string& img_str = img.get_ref<const std::string&>();

                // Decode/preprocess up front so an invalid image (e.g. bad
                // base64) never gets an image-soft-token placeholder in the
                // template below; otherwise image_payload.images would fall
                // out of sync with the placeholders and the prompt would
                // still try to prefill a nonexistent image.
                qwen3_5vl_image_t image = this->load_image_base64(img_str);
                if (image.width <= 0 || image.height <= 0) {
                    header_print("ERROR", "Skipping invalid base64 image; prefilling language only for this item");
                    continue;
                }

                preprocess_image(image, image_payload._data__processed, max_pixels);
                if (image.grid_h <= 0 || image.grid_w <= 0) {
                    header_print("ERROR", "Skipping image that failed to preprocess");
                    continue;
                }
                count_image_tokens(image);

                image_payload.images.push_back(image);
                image_payload.num_images++;
                total_images++;

                prepared_images.push_back({
                    {"type", "image"},
                    {"image", img}
                });
            }
            if (item.value("role", "") == "tool" && item["content"].is_array()) {
                // normalize_template keeps the original tool text/image order in content.
                // The image payload above follows the same image order; render its placeholders
                // at those positions so the prompt and vision encoder refer to the same result.
                size_t image_index = 0;
                for (const auto& part : item["content"]) {
                    if (part.value("type", "") == "image") {
                        if (image_index >= prepared_images.size())
                            throw ModelRequestError(400, false, "tool image placeholders do not match the image payload");
                        newContent.push_back(std::move(prepared_images[image_index++]));
                    } else if (part.value("type", "") == "text") {
                        newContent.push_back(part);
                    }
                }
                if (image_index != prepared_images.size())
                    throw ModelRequestError(400, false, "tool image placeholders do not match the image payload");
            } else {
                for (auto& image : prepared_images) newContent.push_back(std::move(image));
                newContent.push_back({{"type", "text"}, {"text", item["content"]}});
            }

            // Keep tool and assistant metadata, but never copy the image payload a second
            // time: newContent already holds the template's image data.
            json newItem = {{"role", item["role"]}, {"content", std::move(newContent)}};
            for (auto it = item.begin(); it != item.end(); ++it) {
                if (it.key() != "role" && it.key() != "content" && it.key() != "images")
                    newItem[it.key()] = it.value();
            }
            qwenvl_message.push_back(std::move(newItem));
        }
        templated_text = this->apply_chat_template(qwenvl_message, input.tools, meta_info.continue_final_message);
        header_print("FLM", "Total images: " << total_images);
    }
    else if (!meta_info.text_completion) { // a pure text, usually from the cli
        nlohmann::ordered_json messages;
        nlohmann::ordered_json content;
        content["role"] = "user";
        content["content"] = nlohmann::ordered_json::array();
        
        // Add image objects to content array
        for (int i = 0; i < input.images.size(); i++) {
            nlohmann::ordered_json image_obj;
            image_obj["type"] = "image";
            image_obj["image"] = input.images[i];
            content["content"].push_back(image_obj);
        }
        
        // Add text object to content array
        nlohmann::ordered_json text_obj;
        text_obj["type"] = "text";
        text_obj["text"] = input.prompt;
        content["content"].push_back(text_obj);
        
        messages.push_back(content);
        templated_text = this->apply_chat_template(messages);
    }
    std::vector<int> tokens_init = _encode_prompt(meta_info, input, templated_text);
    if (image_payload.images.empty() && !this->validate_text_prompt_tokens(tokens_init)) {
        throw ModelRequestError(400, false, "the prompt has more image placeholders than images",
                                "invalid_request_error");
    }

    // update the tokens to include the image tokens
    tokens.clear();
    int total_image_tokens = 0;
    // Use image_payload.images.size() (not input.images.size()), because on
    // the REST API path images come from `messages` and input.images is empty.
    for (size_t i = 0; i < image_payload.images.size(); i++) {
        total_image_tokens += image_payload.images[i].grid_h * image_payload.images[i].grid_w;
    }
    tokens.reserve(tokens_init.size() + total_image_tokens);
    // only asked with images: an engine with no image preprocessing refuses them above
    const unsigned int merge_size = image_payload.images.empty() ? 0 : this->vision_geometry.merge_size;
    size_t image_counter = 0;
    for (int i = 0; i < tokens_init.size(); i++) {
        if (tokens_init[i] == image_soft_token_id) {
            // the prompt's own text can spell the placeholder too
            if (image_counter == image_payload.images.size()) {
                throw ModelRequestError(400, false, "the prompt has more image placeholders than images",
                                        "invalid_request_error");
            }
            const size_t image_tokens = image_soft_tokens(image_payload.images[image_counter], merge_size);
            for (size_t j = 0; j < image_tokens; j++) {
                tokens.push_back(image_soft_token_id);
            }
            image_counter++;
        } else {
            tokens.push_back(tokens_init[i]);
        }
    }
    const bool preserve = meta_info.preserve_prompt_tokens();
    this->_validate_prompt_capacity(
        meta_info, tokens.size(),
        this->prompt_trim_tokens(preserve),
        input.requested_max_new_tokens);

    this->profiler_list[TKOEN_ENCODE_TIME].stop(tokens.size());
    return true;
}

bool Qwen3_5VL::insert(chat_meta_info_t& meta_info, lm_uniform_input_t& input, std::function<bool()> is_cancelled) {
    constexpr int image_soft_token_id = 248056;
    const bool oga = this->backend_id() == flm::backend::kOgaHipepBackendId;
    qwen3_5vl_image_payload_t image_payload;
    std::vector<int> tokens;
    if (!this->_build_tokens(meta_info, input, image_payload, tokens)) {
        return false;
    }

    // ---- prefix slots: resume from the longest saved prefix of this prompt ----
    // Qwen3.5's generate() appends its own thinking preamble. Qwen4 and continued
    // messages prefill the entire rendered prompt.
    const size_t trim_tokens = this->prompt_trim_tokens(meta_info.preserve_prompt_tokens());
    qwen3_5vl_npu* slot_eng = dynamic_cast<qwen3_5vl_npu*>(this->lm_engine);
    const bool slot_mode = this->prefix_cache_.enabled() && slot_eng != nullptr && meta_info.restore_allowed && tokens.size() > trim_tokens;
    size_t match_len = 0;
    std::vector<int> full_tokens;          // what this prompt leaves in the engine
    std::vector<uint64_t> image_hashes;    // content of each of its images
    if (!image_payload.images.empty()) {
        // over the whole payload, before any drop: the slot cache and the prompt-cache plan both use them
        image_hashes = prefix_image_hashes(image_payload, this->vision_geometry.patch_size,
                                           this->vision_geometry.temporal_patch_size);
    }
    if (this->prefix_cache_.enabled() && !slot_mode) {
        // the single-checkpoint path below moves the engine on without telling the cache
        this->prefix_cache_.forget_all();
    }
    if (slot_mode) {
        full_tokens.assign(tokens.begin(), tokens.end() - trim_tokens);
        match_len = this->_prefix_resume(this->prefix_cache_, full_tokens, image_hashes);
    }

    // The tokens of an image tell only its size, so a prompt can match the checkpoint's tokens with other images.
    std::vector<uint64_t> oga_image_hashes;
    if (oga) {
        oga_image_hashes = image_hashes;
        const std::vector<uint64_t>& held = this->checkpoint_image_hashes_;
        if (!this->checkpoint_his.empty() &&
            (held.size() > oga_image_hashes.size() || !std::equal(held.begin(), held.end(), oga_image_hashes.begin()))) {
            header_print("FLM", "The prompt's images differ from the cached ones, clearing context...");
            this->clear_context();
        }
    }

    // An engine that would replay the whole history after a restore continues
    // the history it ran instead, when the prompt is that history going on.
    std::vector<int> rendered;
    const bool continued = !slot_mode && meta_info.restore_allowed && this->backend_ &&
                           !this->backend_->keeps_state_on_restore() &&
                           this->_continue_verbatim(tokens, input.requested_max_new_tokens, rendered);

    // hardware
    int restore_idx = -1;
    if (!slot_mode && meta_info.restore_allowed && !continued) {
        // an engine without a checkpoint keeps what it holds
        restore_idx = this->lm_engine->restore();
        if (restore_idx >= 0) {
            this->total_tokens = restore_idx;
            this->_restore_history(); // restore the token history to be consistent with the restored KV cache, which is crucial for correct functioning of _shared_insert's prefix-matching logic
        }
    }

    size_t n = tokens.size();
    tokens.resize(n - trim_tokens);

    // ---- prompt cache: drop the images the engine already holds ----
    // The payload holds the pixels of every image of the prompt, but _shared_insert prefills only what follows the
    // part of the prompt the engine keeps; ask for that skip on the exact tokens it will get, against the history
    // it will compare with (restored, resumed from a slot, or live), and drop the images inside it.
    std::vector<prompt_media_t> media;
    if (!image_payload.images.empty()) {
        const unsigned int merge_size = this->vision_geometry.merge_size;
        std::vector<size_t> image_tokens;
        image_tokens.reserve(image_payload.images.size());
        for (const auto& img : image_payload.images) {
            image_tokens.push_back(image_soft_tokens(img, merge_size));
        }
        prompt_media_from_counts(tokens, image_soft_token_id, image_tokens, prompt_media_t::kImage, media);
        // so a different picture of the same size is not taken for the cached one (0 means "not hashed")
        for (size_t i = 0; i < media.size(); i++) {
            media[i].hash = image_hashes[i] != 0 ? image_hashes[i] : 1;
        }
    }
    const prompt_reuse_t plan = this->_plan_reuse(tokens, media);

    const size_t images_to_drop = plan.skipped_media[prompt_media_t::kImage];
    if (images_to_drop > 0) {
        // Per-image bf16 footprint depends on runtime patch/temporal
        // config carried by the engine.
        const unsigned patch_size = this->vision_geometry.patch_size;
        const unsigned temporal_patch = this->vision_geometry.temporal_patch_size;

        size_t bf16_to_drop = 0;
        for (size_t i = 0; i < images_to_drop; i++) {
            const auto& img = image_payload.images[i];
            bf16_to_drop +=
                static_cast<size_t>(img.grid_h) * patch_size *
                static_cast<size_t>(img.grid_w) * patch_size *
                3u * temporal_patch;
        }
        image_payload.images.erase(
            image_payload.images.begin(),
            image_payload.images.begin() + images_to_drop);
        image_payload.num_images -= static_cast<int>(images_to_drop);
        if (bf16_to_drop >= image_payload._data__processed.size()) {
            image_payload._data__processed.clear();
        } else {
            image_payload._data__processed.erase(
                image_payload._data__processed.begin(),
                image_payload._data__processed.begin() + bf16_to_drop);
        }
    }

    // one past the last image token, relative to the tokens that survive _shared_insert's skip (0: no image left)
    const int last_image_token_index = static_cast<int>(plan.media_end);
    const bool has_images = image_payload.num_images > 0;

    if (slot_mode) {
        return this->_prefix_insert(this->prefix_cache_, meta_info, tokens, full_tokens, image_hashes, match_len, "<|im_start|>user",
                                    has_images ? static_cast<void*>(&image_payload) : nullptr, last_image_token_index, is_cancelled);
    }

    // OGA takes the pixels as float16, one block per image
    flm::oga::OgaVisionInput oga_vision;
    if (oga && has_images) {
        const qwen3_5vl_vision_geometry_t& geometry = this->vision_geometry;
        const size_t values = size_t{3} * geometry.temporal_patch_size * geometry.patch_size * geometry.patch_size;
        size_t offset = 0;
        for (const auto& img : image_payload.images) {
            flm::oga::OgaImage image;
            image.grid_h = img.grid_h;
            image.grid_w = img.grid_w;
            const size_t count = static_cast<size_t>(img.grid_h) * img.grid_w * values;
            if (offset + count > image_payload._data__processed.size()) {
                throw std::runtime_error("image payload holds fewer pixels than its images");
            }
            const bf16* from = image_payload._data__processed.data() + offset;
            image.pixels.resize(count);
            std::transform(from, from + count, image.pixels.begin(),
                           [](const bf16& value) { return flm::oga::FloatToHalf(static_cast<float>(value)); });
            offset += count;
            oga_vision.images.push_back(std::move(image));
        }
    }
    void* payload = !has_images ? nullptr : oga ? static_cast<void*>(&oga_vision) : static_cast<void*>(&image_payload);
    const size_t prompt_tokens = tokens.size();
    bool success = this->_shared_insert(meta_info, tokens, is_cancelled, payload, has_images ? last_image_token_index : 0);

    this->_checkpoint_history();
    if (oga && checkpoint_his.size() >= prompt_tokens) {
        // a shorter history is the previous checkpoint, which a prompt _shared_insert refused leaves as it was
        this->checkpoint_image_hashes_ = std::move(oga_image_hashes);
    }
    if (continued && checkpoint_his.size() >= prompt_tokens) {
        rendered.resize(rendered.size() - trim_tokens);
        this->checkpoint_prompt_ = std::move(rendered);
    } else {
        this->checkpoint_prompt_.clear();
    }
    int checkpoint_idx = this->lm_engine->checkpoint();
    return success;
}

std::string Qwen3_5VL::generate(chat_meta_info_t& meta_info, int length_limit, std::ostream& os, std::function<bool()> is_cancelled) {
    // Qwen4 and continued messages start from the sample taken after prefilling the full prompt.
    if (meta_info.continue_final_message || this->qwen4_template_) {
        return this->_shared_generate(meta_info, length_limit, os, std::move(is_cancelled));
    }
    qwen3_5vl_npu* engine = this->_speculation_engine();
    // Past the verify's longest context every step would decline: the preamble's prefill (which feeds the drafter)
    // and the declines would only make the reply slower than plain decoding. 4: the longer preamble.
    const auto lead = generate_engine_lead(meta_info.preserve_prompt_tokens());
    if (engine && !engine->speculation_fits(this->lm_engine->get_current_context_length() + lead)) engine = nullptr;
    if (engine) {
        std::string result = this->_speculative_generate(meta_info, length_limit, os, std::move(is_cancelled));
        // A drafter that drafts badly costs only speed (verify overrides every rejected draft), so say how it did.
        // Counted since the session started (clear_context()).
        if (engine->speculation_cycles() > 0) header_print("FLM", engine->speculation_stats() + ".");
        release_idle_heap();
        return result;
    }
    if (meta_info.text_completion) {
        return this->_shared_generate(meta_info, length_limit, os, std::move(is_cancelled));
    }
    std::vector<int> sampled_tokens;
    std::string result;

    if (length_limit > 0){
        sampled_tokens.reserve(length_limit);
    }
    else{
        sampled_tokens.reserve(4096);
    }
    assert(this->last_token != -1);
    stop_reason_t reason = EOT_DETECTED;

    // The engine runs ahead of total_tokens: the four preamble tokens below are
    // fed to it but only the sampled one is counted, so the next forward lands
    // on row total_tokens + 3, and the extra forward after an EOS one further.
    // Keep that much room under MAX_L, or those forwards write past the end of
    // the engine's KV window and corrupt it for every later request.
    const uint32_t engine_lead = static_cast<uint32_t>(this->generate_engine_lead(meta_info.preserve_prompt_tokens()));
    if (this->total_tokens + engine_lead >= this->MAX_L){
        header_print("WARNING", "Max length reached, stopping generation...");
        meta_info.stop_reason = MAX_LENGTH_REACHED;
        return result;
    }

    this->profiler_list[DECODING_TIME].reset();
    this->profiler_list[TKOEN_DECODE_TIME].reset();
    std::string token_str;
    int sampled_token;
    if(this->enable_think) {
        this->token_history.push_back(think_start_id);
        this->profiler_list[DECODING_TIME].start();
        this->_force_token(meta_info, think_start_id);
        if (this->backend_) this->backend_->skip_next_logits();
        this->lm_engine->forward(think_start_id);
        this->profiler_list[DECODING_TIME].stop(1);
        token_str = this->tokenizer->run_time_decoder(think_start_id);
        result += token_str;
        os << token_str << std::flush;

        // \n
        this->token_history.push_back(198);
        this->profiler_list[DECODING_TIME].start();
        this->_force_token(meta_info, 198);
        buffer<bf16> y = this->lm_engine->forward(198);
        this->profiler_list[DECODING_TIME].stop(1);
        token_str = this->tokenizer->run_time_decoder(198);
        result += token_str;
        // First token of the reasoning block.
        sampled_token = this->_sample(y, meta_info);
        os << token_str << std::flush;
    }
    else{
        this->token_history.push_back(think_start_id);
        // fed for the KV cache only, it never reaches the output
        this->_skip_insert_sample(meta_info);
        if (this->backend_) this->backend_->skip_next_logits();
        this->lm_engine->forward(think_start_id);
        token_str = this->tokenizer->run_time_decoder(think_start_id);

        // \n\n
        this->token_history.push_back(271);
        this->profiler_list[DECODING_TIME].start();
        if (this->backend_) this->backend_->skip_next_logits();
        this->lm_engine->forward(271);
        this->profiler_list[DECODING_TIME].stop(1);
        token_str = this->tokenizer->run_time_decoder(271);
        
        this->token_history.push_back(think_end_id);
        this->profiler_list[DECODING_TIME].start();
        if (this->backend_) this->backend_->skip_next_logits();
        this->lm_engine->forward(think_end_id);
        this->profiler_list[DECODING_TIME].stop(1);
        token_str = this->tokenizer->run_time_decoder(think_end_id);

        this->token_history.push_back(271);
        this->profiler_list[DECODING_TIME].start();
        buffer<bf16> y = this->lm_engine->forward(271);
        this->profiler_list[DECODING_TIME].stop(1);
        token_str = this->tokenizer->run_time_decoder(271);
        sampled_token = this->_sample(y, meta_info);
    }
    if (this->backend_id() == flm::backend::kOgaHipepBackendId) {
        // The preamble has run; reuse the shared capacity, EOS and history handling.
        this->total_tokens = this->lm_engine->get_current_context_length();
        this->last_token = sampled_token;
        return result + this->_shared_generate(meta_info, length_limit, os, std::move(is_cancelled));
    }
    this->total_tokens++;
    // the first sample after the preamble is the reply's first token, and counts toward the limit
    meta_info.generated_tokens++;
    int last_sampled_token = sampled_token;
    this->token_history.push_back(last_sampled_token);
    token_str = this->tokenizer->run_time_decoder(last_sampled_token);
    result += token_str;
    os << token_str << std::flush;

    if (this->is_eos(last_sampled_token)){
        this->lm_engine->forward(last_sampled_token);
    }
    else if (this->total_tokens + engine_lead >= this->MAX_L){
        header_print("WARNING", "Max length reached, stopping generation...");
        reason = MAX_LENGTH_REACHED;
    }
    else if ((length_limit > 0) && (meta_info.generated_tokens >= length_limit)){
        reason = MAX_LENGTH_REACHED;
    }
    else while (true){
        // Running out of window is a truncation; testing here rather than in
        // the loop condition records it.
        if (this->total_tokens + engine_lead >= this->MAX_L){
            header_print("WARNING", "Max length reached, stopping generation...");
            reason = MAX_LENGTH_REACHED;
            break;
        }
        if (is_cancelled()) {
            reason = CANCEL_DETECTED;
            break;
        }
        this->profiler_list[DECODING_TIME].start();
        buffer<bf16> y = this->lm_engine->forward(last_sampled_token);
        this->profiler_list[DECODING_TIME].stop(1);

        this->profiler_list[SAMPLING_TIME].start();
        int sampled_token = this->_sample(y, meta_info);
        this->profiler_list[SAMPLING_TIME].stop(1);
        this->total_tokens++;
        last_sampled_token = sampled_token;

        this->profiler_list[TKOEN_DECODE_TIME].start();
        if (this->is_normal_token(sampled_token)){ // filter out special tokens
            std::string token_str = this->tokenizer->run_time_decoder(sampled_token);
            os << token_str << std::flush;
            result += token_str;
        }
        this->profiler_list[TKOEN_DECODE_TIME].stop(1);
        this->token_history.push_back(sampled_token);
        if (this->is_eos(sampled_token)){
            meta_info.generated_tokens++;
            this->lm_engine->forward(last_sampled_token);
            break;
        }
        meta_info.generated_tokens++;
        if ((length_limit > 0) && (meta_info.generated_tokens >= length_limit)){
            reason = MAX_LENGTH_REACHED;
            break;
        }
    }
    meta_info.decoding_duration = (uint64_t)(time_utils::cast_to_us(this->profiler_list[DECODING_TIME].get_total_time()).first) * 1e3;
    meta_info.stop_reason = reason;
    if (reason != EOT_DETECTED) {
        // Cut short after sampling its last token: no engine has run that one,
        // so the next prompt has to carry it.
        this->token_history.pop_back();
    }

    std::cout << std::endl;
    this->print_raw_output(result);
    
    return result;
}

qwen3_5vl_npu* Qwen3_5VL::_speculation_engine() {
    auto* engine = dynamic_cast<qwen3_5vl_npu*>(this->lm_engine);
    // FLM_DISABLE_SPECULATION=1 decodes one token at a time with the drafter loaded, to compare against plain
    // decoding (output, logprobs) on the same build
    const char* no_spec = std::getenv("FLM_DISABLE_SPECULATION");
    const bool disabled = no_spec != nullptr && no_spec[0] != '\0' && std::strcmp(no_spec, "0") != 0;
    return engine != nullptr && !disabled && engine->supports_speculation() ? engine : nullptr;
}

std::string Qwen3_5VL::_speculative_generate(chat_meta_info_t& meta_info, int length_limit, std::ostream& os,
                                             std::function<bool()> is_cancelled) {
    auto* engine = static_cast<qwen3_5vl_npu*>(this->lm_engine);   // generate() checked the type
    if (!this->sampler) throw std::runtime_error("speculation needs a sampler");
    std::string result;
    assert(this->last_token != -1);
    stop_reason_t reason = EOT_DETECTED;

    // generate()'s room under MAX_L for the tokens the engine runs ahead of total_tokens
    const uint32_t engine_lead = static_cast<uint32_t>(this->generate_engine_lead(meta_info.preserve_prompt_tokens()));
    if (this->total_tokens + engine_lead >= this->MAX_L) {
        header_print("WARNING", "Max length reached, stopping generation...");
        meta_info.stop_reason = MAX_LENGTH_REACHED;
        return result;
    }

    // Who picks each verify row's token. A greedy request without penalties or a constraint takes the row's argmax,
    // which the engine finds itself. Every other request has every row picked by _sample_row(), so it gets _sample()'s
    // constraint mask, the EOS mask of ignore_eos / min_tokens, the penalties and the seeded draw. The draft is a
    // fixed token (a one-hot q), so keeping it when the draw lands on it and committing the draw otherwise is
    // speculative sampling: every committed token is distributed as plain decoding would draw it.
    // The sampler's rule: a temperature below 1e-6 is greedy (sampler_temp_apply).
    const bool greedy = this->sampler->top_k == 1 || this->sampler->temperature < 1e-6f;
    const bool penalties = this->sampler->rep_penalty != 1.0f || this->sampler->freq_penalty != 0.0f ||
                           this->sampler->pre_penalty != 0.0f;
    std::vector<int> chosen;   // the tokens the chooser picked in the current speculate() call
    // Cleared on every way out, so the next request does not inherit this one's sampler or constraint.
    struct chooser_guard {
        qwen3_5vl_npu* engine = nullptr;
        ~chooser_guard() { if (this->engine) this->engine->set_speculation_chooser({}); }
    } guard;
    if (!greedy || penalties || meta_info.constraint) {
        // The engine asks rows in order and stops asking after the first token that differs from its draft or is a
        // stop token, so the chooser sees exactly the committed tokens. An exception out of _sample_row() goes
        // through the engine, which cuts the whole block back before rethrowing it.
        engine->set_speculation_chooser([this, &meta_info, &chosen, greedy, penalties](int row_idx, const float* row,
                                                                                         int vocab) {
            int token = 0;
            if (greedy && !penalties && !meta_info.constraint) {
                for (int i = 1; i < vocab; i++) if (row[i] > row[token]) token = i;
            } else {
                token = this->_sample_row(row, vocab, meta_info, row_idx, greedy && !penalties);
            }
            chosen.push_back(token);
            return token;
        });
        guard.engine = engine;
    }
    // The drafter always drafts 7 (the verify runs blocks of 8); fewer are accepted near the length limits.
    const int SPEC_MAX_DRAFT = 7;
    bool spec_enabled = true;

    this->profiler_list[DECODING_TIME].reset();
    this->profiler_list[TKOEN_DECODE_TIME].reset();

    // generate()'s think preamble, as one prefill: a forward() runs without the drafter's taps, so after a
    // one-token-at-a-time preamble the first cycle would draft without the prompt.
    std::string token_str;
    int last_sampled_token = this->last_token;
    if (!meta_info.text_completion) {
        std::vector<int> preamble;
        if (this->enable_think) {
            preamble = {think_start_id, 198};
            for (int t : preamble) {
                this->_force_token(meta_info, t);
                token_str = this->tokenizer->run_time_decoder(t);
                result += token_str;
                os << token_str << std::flush;
            }
        } else {
            // fed for the KV cache only, it never reaches the output
            preamble = {think_start_id, 271, think_end_id, 271};
            this->_skip_insert_sample(meta_info);
        }
        this->token_history.insert(this->token_history.end(), preamble.begin(), preamble.end());
        this->profiler_list[DECODING_TIME].start();
        buffer<bf16> y = this->lm_engine->prefill(preamble);
        this->profiler_list[DECODING_TIME].stop(this->enable_think ? 2 : 3);   // the steps generate() times
        last_sampled_token = this->_sample(y, meta_info);
    }

    this->total_tokens++;
    // the first sample after the preamble is the reply's first token, and counts toward the limit
    meta_info.generated_tokens++;
    this->token_history.push_back(last_sampled_token);
    if (!meta_info.text_completion || this->is_normal_token(last_sampled_token)) {
        token_str = this->tokenizer->run_time_decoder(last_sampled_token);
        result += token_str;
        os << token_str << std::flush;
    }

    // Commit one token as generate() does: stream it, record it, test the stops. A speculative block ends at its
    // first stop token (the engine has the eos list), so an eos out of a block is its last token, the one a block
    // leaves without a K/V row, and the forward() below gives it its row as in the plain loop.
    auto consume = [&](int token) -> bool {
        this->total_tokens++;
        last_sampled_token = token;
        this->profiler_list[TKOEN_DECODE_TIME].start();
        if (this->is_normal_token(token)) {   // filter out special tokens
            token_str = this->tokenizer->run_time_decoder(token);
            os << token_str << std::flush;
            result += token_str;
        }
        this->profiler_list[TKOEN_DECODE_TIME].stop(1);
        this->token_history.push_back(token);
        meta_info.generated_tokens++;
        if (this->is_eos(token)) {
            this->lm_engine->forward(token);
            return false;
        }
        if ((length_limit > 0) && (meta_info.generated_tokens >= length_limit)) {
            reason = MAX_LENGTH_REACHED;
            return false;
        }
        return true;
    };

    if (this->is_eos(last_sampled_token)) {
        this->lm_engine->forward(last_sampled_token);
    }
    else if (this->total_tokens + engine_lead >= this->MAX_L) {
        header_print("WARNING", "Max length reached, stopping generation...");
        reason = MAX_LENGTH_REACHED;
    }
    else if ((length_limit > 0) && (meta_info.generated_tokens >= length_limit)) {
        reason = MAX_LENGTH_REACHED;
    }
    else while (true) {
        if (this->total_tokens + engine_lead >= this->MAX_L) {
            header_print("WARNING", "Max length reached, stopping generation...");
            reason = MAX_LENGTH_REACHED;
            break;
        }
        if (is_cancelled()) {
            reason = CANCEL_DETECTED;
            break;
        }
        // A block of n tokens has its first n - 1 in the caches already, so it must end within the length limit and
        // the window: size it to the tokens left, and decode the last one plainly.
        const int tokens_left = std::min<int>(
            (length_limit > 0) ? length_limit - meta_info.generated_tokens : SPEC_MAX_DRAFT + 1,
            static_cast<int>(this->MAX_L - engine_lead - this->total_tokens));
        // Without a chooser the rows are the engine's raw argmax, past _sample()'s EOS mask: while ignore_eos /
        // min_tokens forbids an EOS, such a request decodes one token at a time.
        const bool eos_suppressed = meta_info.ignore_eos || meta_info.generated_tokens < meta_info.min_tokens;
        if (spec_enabled && tokens_left > 1 && (guard.engine != nullptr || !eos_suppressed)) {
            this->profiler_list[DECODING_TIME].start();
            chosen.clear();
            std::vector<int> accepted = engine->speculate(last_sampled_token, std::min(SPEC_MAX_DRAFT, tokens_left - 1));
            if (guard.engine && accepted != chosen && !accepted.empty()) {
                // the engine committed tokens the chooser did not pick: decode the rest of the reply one at a time
                size_t at = 0;
                while (at < accepted.size() && at < chosen.size() && accepted[at] == chosen[at]) at++;
                header_print("WARNING", "speculation committed " << accepted.size() << " token(s) for "
                             << chosen.size() << " chosen, first difference at row " << at
                             << "; speculation is off for the rest of this reply");
                spec_enabled = false;
            }
            // charged to the tokens out of it, so tok/s stays comparable with plain decoding
            this->profiler_list[DECODING_TIME].stop(accepted.empty() ? 1 : static_cast<int>(accepted.size()));
            // The first cycle after a prompt brings the prompt's taps into the drafter: prompt work, moved to prefill.
            if (const uint64_t prime_us = engine->last_speculation_prime_us()) {
                this->profiler_list[DECODING_TIME].add_time(-static_cast<int64_t>(prime_us));
                this->profiler_list[PREFILL_TIME].add_time(static_cast<int64_t>(prime_us));
            }
            if (!accepted.empty()) {
                meta_info.insert_sample_pending = false;
                // These never went through _sample(), so their logprobs come from the verify rows they were taken from.
                const float* rows = nullptr;
                int row_count = 0, vocab = 0;
                if (meta_info.logprobs_top_n >= 0) {
                    rows = engine->last_speculation_logits(row_count, vocab);
                    if (!rows || row_count < static_cast<int>(accepted.size())) {
                        throw std::runtime_error("logprobs: the engine returned " + std::to_string(row_count) +
                                                 " logits rows for " + std::to_string(accepted.size()) +
                                                 " speculated tokens");
                    }
                }
                bool go_on = true;
                for (size_t i = 0; i < accepted.size(); i++) {
                    const int tok = accepted[i];
                    if (rows) {
                        const float* row = rows + i * static_cast<size_t>(vocab);
                        sample_logprobs_t raw;
                        raw.top_n = meta_info.logprobs_top_n;
                        raw_logprobs(row, vocab, raw);
                        meta_info.last_sample_logged = this->_record_logprob(meta_info, tok, row[tok], raw);
                    }
                    if (!(go_on = consume(tok))) break;
                }
                if (!go_on) break;
                continue;
            }
            // Empty: the engine declined this step (no room for 8 more rows in its window); decode plainly.
        }

        this->profiler_list[DECODING_TIME].start();
        buffer<bf16> yf = this->lm_engine->forward(last_sampled_token);
        this->profiler_list[DECODING_TIME].stop(1);

        this->profiler_list[SAMPLING_TIME].start();
        int sampled_token = this->_sample(yf, meta_info);
        this->profiler_list[SAMPLING_TIME].stop(1);

        if (!consume(sampled_token)) break;
    }
    meta_info.decoding_duration = (uint64_t)(time_utils::cast_to_us(this->profiler_list[DECODING_TIME].get_total_time()).first) * 1e3;
    meta_info.stop_reason = reason;
    if (reason != EOT_DETECTED) {
        // Cut short after sampling its last token: no engine has run that one,
        // so the next prompt has to carry it.
        this->token_history.pop_back();
    }

    std::cout << std::endl;
    this->print_raw_output(result);
    return result;
}

std::string Qwen3_5VL::show_profile() {
    std::string ss = this->AutoModel::show_profile();
    // Decoding has phases with unrelated costs (extend, draft, verify, commit) inside one speculate() call; the engine
    // times them. Empty before the first cycle, so the plain tag's profile is unchanged.
    if (auto* engine = dynamic_cast<qwen3_5vl_npu*>(this->lm_engine)) ss += engine->speculation_timing();
    return ss;
}

void Qwen3_5VL::clear_context() {
    this->AutoModel::clear_context();
    // The engine counts cycles since it was loaded; a session is the runtime's notion, so the reset is here.
    if (auto* engine = dynamic_cast<qwen3_5vl_npu*>(this->lm_engine)) engine->reset_speculation_stats();
}

std::string Qwen3_5VL::generate_with_prompt(chat_meta_info_t& meta_info, lm_uniform_input_t& input, int length_limit, std::ostream& os) {
    if (!this->insert(meta_info, input)) {
        return "";
    }
    if (this->backend_id() == flm::backend::kOgaHipepBackendId) {
        return this->generate(meta_info, length_limit, os);
    }
    header_print("FLM", "Prompt inserted, starting generation...");
    int checkpoint_idx = this->lm_engine->checkpoint();
    int restore_idx = this->lm_engine->restore();
    header_print_r("FLM", "Checkpoint before generation: " << checkpoint_idx << ", restore point: " << restore_idx << ", user context length: " << this->token_history.size());
    if (this->enable_think) {
        os << "<think>\n" << std::flush;
    }
    return this->_shared_generate(meta_info, length_limit, os);
}
