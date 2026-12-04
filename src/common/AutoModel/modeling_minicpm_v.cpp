/// \file modeling_minicpm_v.cpp
/// \brief MiniCPM_V class
/// \author FastFlowLM Team
/// \date 2026-10-02
/// \version 0.9.28
/// \note This is a source file for the MiniCPM_V class


#include "AutoModel/modeling_minicpm_v.hpp"
#include "AutoModel/backend_contract.hpp"
#include "models/minicpm_v_4_7/flm/aie2p/minicpm_v_4_7_npu.hpp"

#include <chrono>
#include <cstdlib>
#include <fstream>
#include <iomanip>


/************              MiniCPM_V family            **************/
MiniCPM_V::MiniCPM_V(flm_rt::device* npu_device_inst) : AutoModel(npu_device_inst, "MiniCPM_V") {}

void MiniCPM_V::load_model(std::string model_path, json model_info, int default_context_length, bool enable_preemption, const std::string& backend) {
    this->_shared_load_backend(model_path, model_info, default_context_length, enable_preemption, backend);
    this->_load_vision_geometry();
    this->setup_tokenizer(model_path);
    this->sampler.reset();

    // The shipped template renders tools in the same XML format as Qwen3.5.
    this->enable_tool = true;

    // MiniCPM-V ships no sampling defaults of its own; its text tower is
    // Qwen3.5-0.8B's, so start from the Qwen3.5 non-thinking recommendation.
    sampler_config config;
    config.top_k = 20;
    config.top_p = 0.8;
    config.min_p = 0.0;
    config.temperature = 0.7;
    config.rep_penalty = 1.0;
    config.freq_penalty = 0.0f;
    config.pre_penalty = 1.5f;  // measured on minicpm-v-4.7:1b: at 0 a list reply loops; OCR, code unchanged (0 = neutral)

    this->set_sampler(config);
    for (size_t i = 0; i < PROFILER_TYPE_NUM; i++) {
        this->profiler_list[i].reset();
    }
    // The OGA engine has no NPU prefix-slot table. Not calling the export also keeps the NPU
    // engine DLL unloaded, so a host without the NPU driver can run OGA.
    const flm_state_api* state = this->backend_id() == flm::backend::kOgaHipepBackendId
                                     ? nullptr
                                     : minicpm_v_4_7_state_api(this->lm_engine);
    this->_prefix_attach(this->lm_engine, state, 248056); // 248056 = <|image_pad|>
}

void MiniCPM_V::setup_tokenizer(std::string model_path) {
    auto tokenizer_config = this->_shared_setup_tokenizer(model_path);
}

std::string MiniCPM_V::apply_chat_template(nlohmann::ordered_json& messages, nlohmann::ordered_json tools, bool continue_final_message) {
    minja::chat_template_inputs inputs;
    inputs.messages = messages;
    inputs.extra_context = this->extra_context;
    inputs.extra_context["enable_thinking"] = this->enable_think;
    if (!tools.empty() && this->enable_tool)
        inputs.tools = tools;
    return this->_render_chat_template(inputs, continue_final_message);
}

void MiniCPM_V::fail_inference() {
    const bool poisoned = this->backend_ && this->backend_->poisoned();
    this->_shared_after_inference_failure(poisoned);
    throw ModelRequestError(500, true, poisoned
        ? "Inference failed; unload/reload is required because the model is poisoned"
        : "Inference failed; the current conversation was cleared");
}

bool MiniCPM_V::render_prompt(chat_meta_info_t& meta_info, lm_uniform_input_t& input, rendered_prompt& out) {
    constexpr int image_pad = 248056;
    std::string templated_text;
    if (input.messages.empty() && input.prompt.empty()) {
        header_print("WARNING", "No messages or prompt provided");
        return false;
    }

    if (!input.audios.empty()) {
        header_print("WARNING", "MiniCPM-V has no audio input, ignoring " << input.audios.size() << " audio input(s)");
        input.audios.clear();
        input.audio_payload_types.clear();
    }

    const bool oga = this->backend_id() == flm::backend::kOgaHipepBackendId;
    // is_vlm is set from config.json's vision_model_weight; without it the engine
    // has no vision tower, so images are dropped here rather than failing there.
    // An OGA package has no such key: its vision model runs when the package
    // states the preprocessing (_load_vision_geometry).
    const bool vlm = oga ? this->vision_geometry_.valid()
                         : this->lm_config && this->lm_config->get<bool>("is_vlm", false);

    // One layout per picture, in prompt order; the payload holds their VIEWS:
    // image_payload for the NPU engine, oga_vision for the OGA one.
    minicpm_v_image_payload_t& image_payload = out.image_payload;
    image_payload.num_images = 0;
    flm::oga::OgaVisionInput& oga_vision = out.oga_vision;
    std::vector<image_layout>& layouts = out.layouts;
    // Without a shared budget, a prompt of many large pictures would be preprocessed whole
    // before the context check refuses it. On OGA, refuse once the pictures alone pass the context.
    size_t picture_tokens = 0;
    auto add_chw = [&](image_data_t& chw, int max_slice_nums = 0) {
        layouts.push_back(this->preprocess_image(chw, image_payload, oga ? &oga_vision : nullptr, max_slice_nums));
        image_reader_.recycle(chw);
        picture_tokens += (size_t)layouts.back().tokens;
        if (const size_t cap = this->decode_cap(); oga && picture_tokens >= cap) {
            throw ModelRequestError(400, false,
                "Request exceeds the " + std::to_string(cap) + "-token limit of backend '" + this->backend_id() +
                "': the first " + std::to_string(layouts.size()) + " image(s) alone have " +
                std::to_string(picture_tokens) + " image tokens");
        }
        return true;
    };
    auto add_image = [&](const std::string& source, bool base64) {
        image_data_t chw;
        if (!this->load_image(source, base64, chw)) {
            header_print("ERROR", "Skipping image that failed to load");
            return false;
        }
        return add_chw(chw);
    };
    // A raw frame joins the same path as a decoded picture: from here on it is the pixels a decoder would have left.
    auto add_raw = [&](const nlohmann::ordered_json& ref) {
        const auto& r = ref.at("rgb8");
        const size_t batch = r.at("batch").get<size_t>();
        const int frame = r.at("frame").get<int>();
        if (batch >= input.raw_rgb8.size() || frame < 0 || frame >= input.raw_rgb8[batch]->frames) {
            header_print("ERROR", "Skipping raw frame that does not exist");
            return false;
        }
        const auto& b = *input.raw_rgb8[batch];
        image_data_t decoded, chw;
        if (!image_reader_.from_rgb8(b.frame(frame), b.height, b.width, decoded)
            || !image_reader_.reorder_hwc_to_chw(decoded, chw)) {
            image_reader_.recycle(decoded);
            header_print("ERROR", "Skipping raw frame that failed to load");
            return false;
        }
        image_reader_.recycle(decoded);
        return add_chw(chw, b.max_slice_nums);
    };

    if (!input.messages.empty()) { // already a formated messages, usually from REST API
        nlohmann::ordered_json messages = nlohmann::ordered_json::array();
        for (auto& message : input.messages) {
            message.erase("audios");
            if (!message.contains("images")) {
                messages.push_back(message);
                continue;
            }
            if (!vlm) {
                header_print("WARNING", "this MiniCPM-V package has no vision tower, ignoring " << message["images"].size() << " image(s)");
                message.erase("images");
                messages.push_back(message);
                continue;
            }
            // Decode/preprocess up front so an invalid image never gets a
            // placeholder in the template below.
            nlohmann::ordered_json content = nlohmann::ordered_json::array();
            for (const auto& img : message["images"]) {
                if (img.is_object() ? add_raw(img) : add_image(img.get<std::string>(), true)) {
                    content.push_back({ {"type", "image"} });
                }
            }
            content.push_back({ {"type", "text"}, {"text", message["content"]} });
            messages.push_back({ {"role", message["role"]}, {"content", content} });
        }
        templated_text = this->apply_chat_template(messages, input.tools, meta_info.continue_final_message);
    }
    else if (!input.prompt.empty()) { // a pure text, usually from the cli
        nlohmann::ordered_json messages;
        nlohmann::ordered_json content = nlohmann::ordered_json::array();
        if (!input.images.empty() && !vlm) {
            header_print("WARNING", "this MiniCPM-V package has no vision tower, ignoring " << input.images.size() << " image(s)");
        }
        else {
            for (const auto& path : input.images) {
                if (add_image(path, false)) {
                    content.push_back({ {"type", "image"} });
                }
            }
        }
        content.push_back({ {"type", "text"}, {"text", input.prompt} });
        messages.push_back({ {"role", "user"}, {"content", content} });
        templated_text = this->apply_chat_template(messages);
    }
    input.images.clear();
    input.image_payload_types.clear();

    // Expand each picture's single <|image_pad|> to the processor's placeholder.
    std::vector<int> tokens_init = this->tokenizer->encode(templated_text);
    std::vector<int>& tokens = out.tokens;
    // Each picture's whole placeholder, <image_id> through its last </slice> / </image>: the
    // prompt cache must not split it, and the first prefill chunk must hold it whole.
    std::vector<prompt_media_t>& media = out.media;
    // Content of each VIEW of the pictures, over the full payload: the slot cache keys on these, and each
    // picture's media hash folds its views so a swapped image of the same geometry is not reused.
    std::vector<uint64_t>& image_hashes = out.image_hashes;
    if (oga) {
        // as prefix_image_hashes: the view's grid, then its pixels
        for (const flm::oga::OgaImage& view : oga_vision.images) {
            const uint64_t seed = 0xcbf29ce484222325ull ^ ((uint64_t)view.grid_h << 32 | (uint64_t)view.grid_w);
            image_hashes.push_back(prefix_hash_bytes(view.pixels.data(), view.pixels.size() * sizeof(view.pixels[0]), seed));
        }
    }
    else if (!layouts.empty()) {
        image_hashes = prefix_image_hashes(image_payload, this->vision_geometry_.patch_size, this->vision_geometry_.temporal_patch_size);
    }
    {
        size_t first_view = 0;
        size_t extra = 0;
        for (const auto& l : layouts) extra += (size_t)l.tokens + 16 + 3 * (size_t)l.views;
        tokens.reserve(tokens_init.size() + extra);
        size_t picture = 0;
        for (int id : tokens_init) {
            if (id != image_pad) {
                tokens.push_back(id);
                continue;
            }
            if (picture >= layouts.size()) {
                header_print("ERROR", "the prompt has more <|image_pad|> than images");
                meta_info.error_message = "The prompt has more <|image_pad|> than images";
                return false;
            }
            const std::vector<int> ph = this->image_placeholder(layouts[picture], (int)picture);
            prompt_media_t m;
            m.kind = prompt_media_t::kImage;
            m.begin = tokens.size();
            tokens.insert(tokens.end(), ph.begin(), ph.end());
            m.end = tokens.size();
            // seed: the slice grid; bytes: its views' hashes (each already covers that view's grid and pixels)
            const image_layout& l = layouts[picture];
            const uint64_t seed = 0xcbf29ce484222325ull ^ ((uint64_t)l.views << 40 | (uint64_t)l.rows << 20 | (uint64_t)l.cols);
            m.hash = prefix_hash_bytes(image_hashes.data() + first_view, (size_t)l.views * sizeof(uint64_t), seed);
            if (m.hash == 0) m.hash = 1; // 0 means "not hashed"
            first_view += (size_t)l.views;
            media.push_back(m);
            picture++;
        }
        if (picture != layouts.size()) {
            header_print("ERROR", "the prompt has " << picture << " <|image_pad|> for " << layouts.size() << " images");
            meta_info.error_message = "The prompt has " + std::to_string(picture) + " <|image_pad|> for " + std::to_string(layouts.size()) + " images";
            return false;
        }
    }
    return true;
}

bool MiniCPM_V::insert(chat_meta_info_t& meta_info, lm_uniform_input_t& input, std::function<bool()> is_cancelled) {
    this->_shared_guard_poisoned();
    // preprocess
    this->profiler_list[TKOEN_ENCODE_TIME].start();
    rendered_prompt rendered;
    if (!this->render_prompt(meta_info, input, rendered)) {
        return false;
    }
    const bool oga = this->backend_id() == flm::backend::kOgaHipepBackendId;
    std::vector<int>& tokens = rendered.tokens;
    std::vector<prompt_media_t>& media = rendered.media;
    std::vector<uint64_t>& image_hashes = rendered.image_hashes;
    std::vector<image_layout>& layouts = rendered.layouts;
    minicpm_v_image_payload_t& image_payload = rendered.image_payload;
    flm::oga::OgaVisionInput& oga_vision = rendered.oga_vision;

    if (oga) {
        // Checked here, before the generation prompt's think tokens are cut from the prefill.
        this->_shared_validate_capacity(tokens.size(), input.requested_max_new_tokens);
    }

    this->profiler_list[TKOEN_ENCODE_TIME].stop(tokens.size());

    // ---- prefix slots: resume from the longest saved prefix of this prompt ----
    // The generation prompt ends in "<think>\n" (2 tokens) or, with thinking off, "<think>\n\n</think>\n\n" (4): decode() feeds them,
    // the next turn does not render them, so they are left out of what is saved. A continued message has no generation
    // prompt: all its tokens are the client's text and stay.
    const size_t think_trim = meta_info.continue_final_message ? 0 : (this->enable_think ? 2 : 4);
    const bool slot_mode = this->_prefix_slot_mode(meta_info, tokens.size(), think_trim);
    size_t match_len = 0;
    std::vector<int> full_tokens;          // what this prompt leaves in the engine
    if (slot_mode) {
        full_tokens.assign(tokens.begin(), tokens.end() - think_trim);
        match_len = this->_prefix_resume(this->prefix_cache_, full_tokens, image_hashes);
        // The single checkpoint keeps only the recurrent state and relies on the attention rows staying as they were: a slot request
        // overwrites them, so drop its token history; the path below then has nothing to restore.
        checkpoint_his.clear();
    }
    else {
        this->_prefix_legacy_path(); // the single-checkpoint path below moves the engine on without telling the cache
    }

    if (!slot_mode && meta_info.restore_allowed && !checkpoint_his.empty()) {
        const int restore_idx = this->lm_engine->restore();
        if (restore_idx >= 0) {
            this->total_tokens = restore_idx;
            this->_restore_history(); // restore the token history to be consistent with the restored KV cache, which is crucial for correct functioning of _shared_insert's prefix-matching logic
        }
    }

    // The generation prompt ends in "<think>\n" (2 tokens) or, with thinking
    // off, "<think>\n\n</think>\n\n" (4 tokens). Leave them out of the prompt so
    // the checkpoint lands right after "<|im_start|>assistant\n"; decode()
    // feeds them back.
    tokens.resize(tokens.size() - think_trim);

    // Prompt-cache aware image alignment: _shared_insert skips the part of `tokens`
    // the engine already holds, so the payload must lose exactly the pictures (all
    // of their views) inside that skip. _plan_reuse decides it with _shared_insert's
    // rule on _shared_insert's inputs: token_history after the restore / slot resume
    // above and `tokens` after the think trim. The pictures sit before the trimmed
    // generation prompt, so their spans still hold.
    const prompt_reuse_t plan = this->_plan_reuse(tokens, media);
    {
        const size_t drop_pictures = plan.skipped_media[prompt_media_t::kImage];
        size_t drop_views = 0, drop_values = 0;
        for (size_t i = 0; i < drop_pictures; i++) {
            drop_views += (size_t)layouts[i].views;
            drop_values += layouts[i].values;
        }
        if (drop_pictures > 0 && oga) {
            oga_vision.images.erase(oga_vision.images.begin(), oga_vision.images.begin() + drop_views);
        }
        else if (drop_pictures > 0) {
            image_payload.images.erase(image_payload.images.begin(), image_payload.images.begin() + drop_views);
            image_payload._data__processed.erase(image_payload._data__processed.begin(),
                                                 image_payload._data__processed.begin() + drop_values);
            image_payload.num_images = (unsigned)image_payload.images.size();
        }
    }

    // The payload rides on the first prefill chunk only, so that chunk must hold
    // every image GROUP whole -- through the </slice> / </image> that close it,
    // which the canvas m-rope positions too -- not just up to the last pad row.
    // The media spans end there, so media_end is that length past the skip.
    const int first_len_run = (int)plan.media_end;
    const bool has_images = oga ? !oga_vision.images.empty() : !image_payload.images.empty();
    void* const payload = !has_images ? nullptr
                        : oga ? static_cast<void*>(&oga_vision) : static_cast<void*>(&image_payload);

    // The NPU engine prefills this whole span in one go, and the buffer it allocates for it is about 123.5 KB per token,
    // which no longer fits a 32-bit size at 2^31 / 123540 = 17382 tokens (measured: 17221 runs, 17.5k fails in
    // xrt::ext::bo, poisoning the request). Refuse it up front, before anything reaches the NPU.
    constexpr int kMaxImagePrefillTokens = 17300;
    if (!oga && has_images && first_len_run > kMaxImagePrefillTokens) {
        this->_shared_after_inference_failure(false);
        throw ModelRequestError(400, true,
            "The pictures take " + std::to_string(first_len_run) + " prompt tokens; at most " +
            std::to_string(kMaxImagePrefillTokens) + " can be prefilled with them. Send fewer or smaller images/frames.",
            "invalid_request_error");
    }

    // FLM_MINICPM_V_DUMP=<dir>: the payload and the prompt exactly as the engine
    // gets them, for scoring the preprocessing against the HF processor
    // (pixels.bf16 raw, or pixels.f16 on OGA, views.txt "h w" per view, tokens.txt one id per line).
    if (const char* dump = std::getenv("FLM_MINICPM_V_DUMP"); dump && *dump) {
        const std::string dir(dump);
        std::ofstream vf(dir + "/views.txt");
        if (oga) {
            std::ofstream pf(dir + "/pixels.f16", std::ios::binary);
            for (const auto& v : oga_vision.images) {
                pf.write(reinterpret_cast<const char*>(v.pixels.data()), v.pixels.size() * sizeof(v.pixels[0]));
                vf << v.grid_h << " " << v.grid_w << "\n";
            }
        }
        else {
            std::ofstream(dir + "/pixels.bf16", std::ios::binary)
                .write(reinterpret_cast<const char*>(image_payload._data__processed.data()),
                       image_payload._data__processed.size() * sizeof(bf16));
            for (const auto& v : image_payload.images) vf << v.grid_h << " " << v.grid_w << "\n";
        }
        std::ofstream tf(dir + "/tokens.txt");
        for (int t : tokens) tf << t << "\n";
        header_print("FLM", "dumped the image payload and prompt to " << dir);
    }

    if (slot_mode) {
        try {
            return this->_prefix_insert(this->prefix_cache_, meta_info, tokens, full_tokens, image_hashes, match_len, "<|im_start|>user",
                                        payload, first_len_run, is_cancelled,
                                        input.requested_max_new_tokens);
        } catch (const ModelRequestError&) {
            throw;
        } catch (...) {
            this->fail_inference();
        }
    }

    bool success = false;
    try {
        success = this->_shared_insert(meta_info, tokens, is_cancelled, payload,
                                       has_images ? first_len_run : 0, input.requested_max_new_tokens);
    } catch (const ModelRequestError&) {
        throw;
    } catch (...) {
        this->fail_inference();
    }

    this->_checkpoint_history();
    this->lm_engine->checkpoint();
    return success;
}

std::string MiniCPM_V::generate(chat_meta_info_t& meta_info, int length_limit, std::ostream& os, std::function<bool()> is_cancelled) {
    this->_shared_guard_poisoned();
    try {
        return this->decode(meta_info, length_limit, os, std::move(is_cancelled));
    } catch (const ModelRequestError&) {
        throw;
    } catch (...) {
        this->fail_inference();
    }
}

std::string MiniCPM_V::decode(chat_meta_info_t& meta_info, int length_limit, std::ostream& os, std::function<bool()> is_cancelled) {
    std::string result;
    assert(this->last_token != -1);
    stop_reason_t reason = EOT_DETECTED;

    this->profiler_list[DECODING_TIME].reset();
    this->profiler_list[TKOEN_DECODE_TIME].reset();
    // Some backends refuse to decode past a limit of their own, below MAX_L.
    const uint32_t decode_cap = this->decode_cap();

    // The tail of the generation prompt that insert() held back. A continued
    // message held nothing back: it goes on from the sample insert() made.
    const std::vector<int> think_prefix = meta_info.continue_final_message
        ? std::vector<int>{}
        : this->enable_think
        ? std::vector<int>{ think_start_id, 198 }                     // <think>\n
        : std::vector<int>{ think_start_id, 271, think_end_id, 271 }; // <think>\n\n</think>\n\n
    if (this->total_tokens + think_prefix.size() >= decode_cap) {
        header_print("WARNING", "Max length reached, stopping generation...");
        meta_info.stop_reason = MAX_LENGTH_REACHED;
        return result;
    }
    // The first prefix forward is left out of DECODING_TIME, as Qwen3_5VL does,
    // so `flm bench` measures decode speed the same way as for qwen3.5:0.8b.
    buffer<bf16> y;
    if (!this->enable_think && !think_prefix.empty()) {
        // fed for the KV cache only, it never reaches the output
        this->_skip_insert_sample(meta_info);
    }
    for (size_t i = 0; i < think_prefix.size(); i++) {
        if (this->enable_think) this->_force_token(meta_info, think_prefix[i]);
        this->token_history.push_back(think_prefix[i]);
        if (i > 0) this->profiler_list[DECODING_TIME].start();
        // only the last one's logits are sampled
        if (i + 1 < think_prefix.size() && this->backend_) this->backend_->skip_next_logits();
        y = this->lm_engine->forward(think_prefix[i]);
        if (i > 0) this->profiler_list[DECODING_TIME].stop(1);
        this->total_tokens++;
    }
    if (this->enable_think) {
        // Echo the opening tag so the output parser enters reasoning mode.
        for (int id : think_prefix) {
            std::string token_str = this->tokenizer->run_time_decoder(id);
            result += token_str;
            os << token_str << std::flush;
        }
    }
    int sampled_token = think_prefix.empty() ? this->last_token : this->_sample(y, meta_info);

    while (true) {
        this->profiler_list[TKOEN_DECODE_TIME].start();
        if (this->is_normal_token(sampled_token)){ // filter out special tokens
            std::string token_str = this->tokenizer->run_time_decoder(sampled_token);
            os << token_str << std::flush;
            result += token_str;
        }
        this->profiler_list[TKOEN_DECODE_TIME].stop(1);
        this->token_history.push_back(sampled_token);
        meta_info.generated_tokens++;

        if (this->is_eos(sampled_token)){
            // Keep the kv cache aligned with token_history for a following turn.
            if (this->forward_on_eos &&
                (!this->backend_ || this->backend_->forwards_past_eos()) &&
                this->total_tokens < decode_cap) {
                this->lm_engine->forward(sampled_token);
                this->total_tokens++;
            } else {
                // The engine never ran it, so the next prompt has to carry it.
                this->token_history.pop_back();
            }
            break;
        }
        if ((length_limit > 0) && (meta_info.generated_tokens >= length_limit)){
            reason = MAX_LENGTH_REACHED;
            break;
        }
        if (this->total_tokens >= decode_cap){
            header_print("WARNING", "Max length reached, stopping generation...");
            reason = MAX_LENGTH_REACHED;
            break;
        }
        if (is_cancelled()) {
            reason = CANCEL_DETECTED;
            break;
        }

        this->profiler_list[DECODING_TIME].start();
        y = this->lm_engine->forward(sampled_token);
        this->profiler_list[DECODING_TIME].stop(1);
        this->total_tokens++;

        this->profiler_list[SAMPLING_TIME].start();
        sampled_token = this->_sample(y, meta_info);
        this->profiler_list[SAMPLING_TIME].stop(1);
    }
    meta_info.decoding_duration = (uint64_t)(time_utils::cast_to_us(this->profiler_list[DECODING_TIME].get_total_time()).first) * 1e3;
    meta_info.stop_reason = reason;
    if (reason != EOT_DETECTED) {
        // Cut short after sampling its last token: no engine has run that one,
        // so the next prompt has to carry it.
        this->token_history.pop_back();
    }

    std::cout << std::endl;
    if (this->log_raw_output) {
        this->print_raw_output(result);
    }
    return result;
}

size_t MiniCPM_V::batch_rows() const {
    return this->backend_ && this->backend_id() == flm::backend::kOgaHipepBackendId ? this->backend_->batch_rows() : 0;
}

void MiniCPM_V::generate_batch(std::vector<chat_batch_turn_t>& turns, int length_limit, std::function<bool()> is_cancelled) {
    this->_shared_guard_poisoned();
    const size_t most = this->batch_rows();
    if (most == 0) {
        throw ModelRequestError(400, false, "MiniCPM-V runs a batch of conversations on the oga-hipep backend only");
    }
    // The generation prompt ends in "<think>\n" (2 tokens) or, with thinking off, "<think>\n\n</think>\n\n" (4). insert()
    // holds them back for the next turn's prompt cache; a batch keeps nothing for a next turn and prefills them.
    const size_t think_trim = this->enable_think ? 2 : 4;
    constexpr size_t kTailTokens = 32; // what _begin_turn reads
    // Every conversation is rendered before any runs, so one that cannot run refuses them all.
    std::vector<rendered_prompt> prompts(turns.size());
    for (size_t i = 0; i < turns.size(); i++) {
        chat_meta_info_t& meta = turns[i].meta_info;
        if (meta.continue_final_message || meta.constraint || meta.ignore_eos || meta.min_tokens > 0 || meta.logprobs_top_n >= 0) {
            throw ModelRequestError(400, false, "A batch takes no continued message, constraint, ignore_eos, min_tokens or logprobs");
        }
        if (!this->render_prompt(meta, turns[i].input, prompts[i]) || prompts[i].tokens.size() <= think_trim) {
            throw ModelRequestError(400, false, "Conversation " + std::to_string(i) + " of the batch cannot run" +
                                                    (meta.error_message.empty() ? std::string() : ": " + meta.error_message));
        }
        const std::vector<int>& tokens = prompts[i].tokens;
        this->_shared_validate_capacity(tokens.size(), turns[i].input.requested_max_new_tokens);
        // as insert() reports a prompt: without the generation prompt's think tokens
        const size_t shown = tokens.size() - think_trim;
        meta.prompt_tokens = (int)shown;
        meta.cached_prompt_tokens = 0;
        meta.generated_tokens = 0;
        this->_begin_turn(meta, std::vector<int>(tokens.begin() + (shown > kTailTokens ? shown - kTailTokens : 0), tokens.begin() + shown));
        turns[i].text.clear();
    }

    // The rows of a batch are prompts of one length. Each batch takes the first conversation not run yet and the next ones
    // of its length, so conversations given in an order that puts equal lengths together run in that order.
    std::vector<char> taken(turns.size(), 0);
    for (size_t first = 0; first < turns.size(); first++) {
        if (taken[first]) {
            continue;
        }
        if (is_cancelled()) {
            for (size_t i = first; i < turns.size(); i++) {
                if (!taken[i]) turns[i].meta_info.stop_reason = CANCEL_DETECTED;
            }
            return;
        }
        std::vector<size_t> members;
        for (size_t i = first; i < turns.size() && members.size() < most; i++) {
            if (!taken[i] && prompts[i].tokens.size() == prompts[first].tokens.size()) {
                members.push_back(i);
                taken[i] = 1;
            }
        }
        try {
            this->run_batch_rows(turns, prompts, members, length_limit, is_cancelled);
        } catch (const ModelRequestError&) {
            throw;
        } catch (...) {
            this->fail_inference();
        }
    }
}

void MiniCPM_V::run_batch_rows(std::vector<chat_batch_turn_t>& turns, std::vector<rendered_prompt>& prompts,
                               const std::vector<size_t>& members, int length_limit, const std::function<bool()>& is_cancelled) {
    struct row_state {
        std::vector<int> reply;
        stop_reason_t reason = EOT_DETECTED;
        std::chrono::steady_clock::time_point end;
    };
    const size_t length = prompts[members.front()].tokens.size();
    // Some backends refuse to decode past a limit of their own, below MAX_L.
    const uint32_t decode_cap = this->decode_cap();
    std::vector<flm::backend::BatchRow> rows;
    // The model's sampling for every row, each with a penalty window and a random sequence of its own.
    std::vector<Sampler> samplers;
    std::vector<row_state> state(members.size());
    rows.reserve(members.size());
    samplers.reserve(members.size());
    size_t pictures = 0;
    for (const size_t member : members) {
        rendered_prompt& prompt = prompts[member];
        pictures += prompt.layouts.size();
        rows.push_back({std::move(prompt.tokens),
                        prompt.oga_vision.images.empty() ? nullptr : static_cast<void*>(&prompt.oga_vision)});
        samplers.push_back(*this->sampler);
        samplers.back().reset_penalties();
        samplers.back().set_seed(this->sampler->rng_());
    }

    // As decode() ends a turn, in its order. The rows are at one position, so the cap ends them together.
    const flm::backend::BatchPick pick = [&](std::size_t row, const float* logits, std::size_t count) -> std::optional<int> {
        if (count < static_cast<std::size_t>(samplers[row].in_features)) {
            throw std::runtime_error("Backend returned fewer logits than the frontend vocabulary");
        }
        row_state& s = state[row];
        chat_meta_info_t& meta = turns[members[row]].meta_info;
        const int token = samplers[row].sample(logits, nullptr, nullptr);
        s.reply.push_back(token);
        meta.generated_tokens++;
        if (this->is_eos(token)) {
            s.reason = EOT_DETECTED; // not run by the engine, as decode() leaves it on OGA
        } else if (length_limit > 0 && meta.generated_tokens >= length_limit) {
            s.reason = MAX_LENGTH_REACHED;
        } else if (length + (size_t)meta.generated_tokens - 1 >= decode_cap) {
            s.reason = MAX_LENGTH_REACHED;
        } else if (is_cancelled()) {
            s.reason = CANCEL_DETECTED;
        } else {
            return token;
        }
        s.end = std::chrono::steady_clock::now();
        return std::nullopt;
    };

    const auto start = std::chrono::steady_clock::now();
    const flm::backend::BatchTimes times = this->backend_->run_batch(rows, pick);

    int generated = 0;
    for (size_t row = 0; row < members.size(); row++) {
        chat_batch_turn_t& turn = turns[members[row]];
        const row_state& s = state[row];
        std::string& text = turn.text;
        if (this->enable_think) {
            // Echo the opening tag so the output parser enters reasoning mode.
            for (size_t i = length - 2; i < length; i++) text += this->tokenizer->run_time_decoder(rows[row].tokens[i]);
        }
        for (const int token : s.reply) {
            if (this->is_normal_token(token)) text += this->tokenizer->run_time_decoder(token); // filter out special tokens
        }
        const uint64_t until_end = (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(s.end - start).count();
        turn.meta_info.prefill_duration = times.prefill;
        turn.meta_info.decoding_duration = until_end > times.prefill ? until_end - times.prefill : 0;
        turn.meta_info.stop_reason = s.reason;
        generated += turn.meta_info.generated_tokens;
        this->print_raw_output(text);
        prompts[members[row]] = rendered_prompt{}; // the pictures of a conversation that has run
    }
    header_print("FLM", "Batch of " << members.size() << " conversation(s) of " << length << " prompt tokens, " << pictures
                            << " picture(s) in all: prefill " << std::fixed << std::setprecision(3) << times.prefill / 1e9
                            << " s, decode " << times.decode / 1e9 << " s for " << generated << " tokens");
}

std::string MiniCPM_V::generate_with_prompt(chat_meta_info_t& meta_info, lm_uniform_input_t& input, int length_limit, std::ostream& os) {
    if (!this->insert(meta_info, input)) {
        return "";
    }
    // Not _shared_generate: insert() held back the think prefix, which only
    // decode() knows to feed.
    return this->generate(meta_info, length_limit, os);
}
