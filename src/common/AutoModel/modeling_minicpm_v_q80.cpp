/// \file modeling_minicpm_v_q80.cpp
/// \brief MiniCPM_V_Q80 class
/// \author FastFlowLM Team
/// \date 2026-10-02
/// \version 0.9.28
/// \note This is a source file for the MiniCPM_V_Q80 class


#include "AutoModel/modeling_minicpm_v_q80.hpp"
#include "AutoModel/minicpm_v_q80_batch.hpp"
#include "models/minicpm_v_4_7_q80/flm/aie2p/minicpm_v_4_7_q80_npu.hpp"
#include "utils/flm_profile.hpp"

#include <cstdlib>
#include <algorithm>
#include <atomic>
#include <exception>
#include <system_error>
#include <thread>
#include <vector>
#include <fstream>

static bool think_in_prefill() {
    static const bool on = [] {
        const char* e = std::getenv("FLM_MINICPM_V_THINK_IN_PREFILL");
        return e && std::atoi(e) == 1;
    }();
    return on;
}

// How many tokens of the generation prompt insert() holds back for decode() to feed.
static size_t held_back_think_tokens(bool continue_final_message, bool enable_think) {
    if (continue_final_message) return 0;
    if (enable_think) return 2;
    return think_in_prefill() ? 0 : 4;
}

// FLM_MINICPM_V_DUMP=<dir>: the payload and the prompt exactly as the engine
// gets them, for scoring the preprocessing against the HF processor
// (pixels.bf16 raw, views.txt "h w" per view, tokens.txt one id per line).
static void dump_prompt(const std::vector<int>& tokens, const minicpm_v_q80_image_payload_t& image_payload) {
    if (const char* dump = std::getenv("FLM_MINICPM_V_DUMP"); dump && *dump) {
        const std::string dir(dump);
        std::ofstream(dir + "/pixels.bf16", std::ios::binary)
            .write(reinterpret_cast<const char*>(image_payload._data__processed.data()),
                   image_payload._data__processed.size() * sizeof(bf16));
        std::ofstream vf(dir + "/views.txt");
        for (const auto& v : image_payload.images) vf << v.grid_h << " " << v.grid_w << "\n";
        std::ofstream tf(dir + "/tokens.txt");
        for (int t : tokens) tf << t << "\n";
        header_print("FLM", "dumped the image payload and prompt to " << dir);
    }
}

// The engine prefills the pictures' span in one go, and the buffer it allocates for it is about 123.5 KB per token,
// which no longer fits a 32-bit size at 2^31 / 123540 = 17382 tokens (measured: 17221 runs, 17.5k fails in
// xrt::ext::bo, poisoning the request). Refuse it up front, before anything reaches the NPU.
static constexpr int kMaxImagePrefillTokens = 17300;

/************              MiniCPM_V_Q80 family            **************/
MiniCPM_V_Q80::MiniCPM_V_Q80(flm_rt::device* npu_device_inst) : AutoModel(npu_device_inst, "MiniCPM_V_Q80") {}

void MiniCPM_V_Q80::load_model(std::string model_path, json model_info, int default_context_length, bool enable_preemption, const std::string& backend) {
    this->_shared_load_backend(model_path, model_info, default_context_length, enable_preemption, backend);
    this->setup_tokenizer(model_path);
    this->sampler.reset();

    // The shipped template renders tools in the same XML format as Qwen3.5.
    this->enable_tool = true;

    // The model card's recommended instruct-mode sampling (openbmb/MiniCPM-V-4.7-1B README;
    // generation_config.json sets none), as minicpm-v-4.7:1b and the MoE loader. Callers that
    // send no sampling fields get the authors' settings.
    sampler_config config;
    config.top_k = 100;
    config.top_p = 0.95;
    config.min_p = 0.0;
    config.temperature = 0.7;
    config.rep_penalty = 1.03;
    config.freq_penalty = 0.0f;
    config.pre_penalty = 0.0f;

    this->set_sampler(config);
    for (size_t i = 0; i < PROFILER_TYPE_NUM; i++) {
        this->profiler_list[i].reset();
    }
    this->_prefix_attach(this->lm_engine, minicpm_v_4_7_q80_state_api(this->lm_engine), 248056); // 248056 = <|image_pad|>
}

void MiniCPM_V_Q80::setup_tokenizer(std::string model_path) {
    auto tokenizer_config = this->_shared_setup_tokenizer(model_path);
}

std::string MiniCPM_V_Q80::apply_chat_template(nlohmann::ordered_json& messages, nlohmann::ordered_json tools, bool continue_final_message) {
    minja::chat_template_inputs inputs;
    inputs.messages = messages;
    inputs.extra_context = this->extra_context;
    inputs.extra_context["enable_thinking"] = this->enable_think;
    if (!tools.empty() && this->enable_tool)
        inputs.tools = tools;
    return this->_render_chat_template(inputs, continue_final_message);
}

void MiniCPM_V_Q80::fail_inference() {
    if (std::current_exception()) {
        try { throw; }
        catch (const std::exception& e) { header_print("ERROR", "inference failed: " << e.what()); }
        catch (...)                     { header_print("ERROR", "inference failed: non-std exception"); }
    }
    const bool poisoned = this->backend_ && this->backend_->poisoned();
    this->_shared_after_inference_failure(poisoned);
    throw ModelRequestError(500, true, poisoned
        ? "Inference failed; unload/reload is required because the model is poisoned"
        : "Inference failed; the current conversation was cleared");
}

bool MiniCPM_V_Q80::prepare_prompt(chat_meta_info_t& meta_info, lm_uniform_input_t& input, prepared_prompt& out) {
    constexpr int image_pad = 248056;
    // preprocess
    this->profiler_list[TKOEN_ENCODE_TIME].start();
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

    // is_vlm is set from config.json's vision_model_weight; without it the engine
    // has no vision tower, so images are dropped here rather than failing there.
    const bool vlm = this->lm_config && this->lm_config->get<bool>("is_vlm", false);

    // One layout per picture, in prompt order; the payload holds their VIEWS.
    minicpm_v_q80_image_payload_t& image_payload = out.image_payload;
    image_payload.num_images = 0;
    std::vector<image_layout>& layouts = out.layouts;
    auto add_chw = [&](image_data_t& chw, int max_slice_nums = 0) {
        flm_prof::scope prof_prep("app.frame_prep");
        layouts.push_back(this->preprocess_image(chw, image_payload, max_slice_nums));
        if (flm_prof::on()) prof_prep.extra = std::to_string(chw.width) + "x" + std::to_string(chw.height) + " views=" + std::to_string(layouts.back().views);
        image_reader_.recycle(chw);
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
        const auto prof_rgb_start = flm_prof::now();
        if (!image_reader_.from_rgb8(b.frame(frame), b.height, b.width, decoded)
            || !image_reader_.reorder_hwc_to_chw(decoded, chw)) {
            image_reader_.recycle(decoded);
            header_print("ERROR", "Skipping raw frame that failed to load");
            return false;
        }
        image_reader_.recycle(decoded);
        flm_prof::since("app.frame_rgb", prof_rgb_start);
        return add_chw(chw, b.max_slice_nums);
    };
    // FLM_MINICPM_V_PARALLEL_FRAME_PREP (default 1): the pictures of one message are prepared at the same time, one per thread, each into its own
    // payload, then appended in message order: the same layouts and bytes as add_raw / add_image one after the other.
    static const bool parallel_frame_prep = [] { const char* e = std::getenv("FLM_MINICPM_V_PARALLEL_FRAME_PREP"); return e == nullptr || std::atoi(e) != 0; }();
    auto prep_parallel = [&](const nlohmann::ordered_json& images) {
        flm_prof::scope prof_all("app.frame_prep_par");
        struct job_t {
            const nlohmann::ordered_json* img = nullptr;
            const raw_rgb8_batch_t* batch = nullptr;
            int frame = 0;
            bool ok = false;
            image_layout layout;
            minicpm_v_q80_image_payload_t payload;
        };
        const int n = (int)images.size();
        std::vector<job_t> jobs(n);
        for (int i = 0; i < n; i++) {
            jobs[i].img = &images[i];
            if (!images[i].is_object()) continue;
            const auto& r = images[i].at("rgb8");
            const size_t batch = r.at("batch").get<size_t>();
            const int frame = r.at("frame").get<int>();
            if (batch < input.raw_rgb8.size() && frame >= 0 && frame < input.raw_rgb8[batch]->frames) {
                jobs[i].batch = input.raw_rgb8[batch].get();
                jobs[i].frame = frame;
            }
        }
        auto prep_one = [&](job_t& j) {
            image_data_t chw;
            int max_slices = 0;
            if (j.img->is_object()) {
                if (j.batch == nullptr) {
                    header_print("ERROR", "Skipping raw frame that does not exist");
                    return;
                }
                image_data_t decoded;
                const bool loaded = image_reader_.from_rgb8(j.batch->frame(j.frame), j.batch->height, j.batch->width, decoded)
                    && image_reader_.reorder_hwc_to_chw(decoded, chw);
                image_reader_.recycle(decoded);
                if (!loaded) {
                    image_reader_.recycle(chw);
                    header_print("ERROR", "Skipping raw frame that failed to load");
                    return;
                }
                max_slices = j.batch->max_slice_nums;
            } else if (!this->load_image(j.img->get<std::string>(), true, chw)) {
                header_print("ERROR", "Skipping image that failed to load");
                return;
            }
            j.layout = this->preprocess_image(chw, j.payload, max_slices);
            image_reader_.recycle(chw);
            j.ok = true;
        };
        std::vector<std::exception_ptr> errors(n);
        std::atomic<int> next{0};
        auto worker = [&] {
            for (int i = next++; i < n; i = next++) {
                try {
                    prep_one(jobs[i]);
                } catch (...) {
                    errors[i] = std::current_exception();
                }
            }
        };
        const int n_threads = std::min(n, (int)std::max(1u, std::thread::hardware_concurrency() / 2));
        std::vector<std::thread> threads;
        try {
            for (int t = 1; t < n_threads; t++) threads.emplace_back(worker);
        } catch (const std::system_error&) {
            // fewer threads than asked: the ones running and this one share the frames
        }
        worker();
        for (auto& t : threads) t.join();
        for (const auto& e : errors) {
            if (e) std::rethrow_exception(e);
        }
        size_t values = image_payload._data__processed.size();
        for (const auto& j : jobs) values += j.payload._data__processed.size();
        image_payload._data__processed.reserve(values);
        std::vector<bool> added;
        for (auto& j : jobs) {
            added.push_back(j.ok);
            if (!j.ok) continue;
            layouts.push_back(j.layout);
            image_payload._data__processed.insert(image_payload._data__processed.end(), j.payload._data__processed.begin(), j.payload._data__processed.end());
            for (auto& v : j.payload.images) image_payload.images.push_back(std::move(v));
            image_payload.num_images = (unsigned)image_payload.images.size();
        }
        return added;
    };

    bool& single_turn_request = out.single_turn_request; // a REST request with no assistant (or tool) message: nothing earlier in it was answered
    if (!input.messages.empty()) { // already a formated messages, usually from REST API
        single_turn_request = !meta_info.preserve_prompt_tokens();
        for (const auto& message : input.messages) {
            const std::string role = message.contains("role") && message["role"].is_string() ? message["role"].get<std::string>() : std::string();
            if (role != "system" && role != "user") single_turn_request = false;
        }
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
            if (parallel_frame_prep && message["images"].size() > 1) {
                for (bool ok : prep_parallel(message["images"])) {
                    if (ok) content.push_back({ {"type", "image"} });
                }
            } else
            for (const auto& img : message["images"]) {
                if (img.is_object() ? add_raw(img) : add_image(img.get<std::string>(), true)) {
                    content.push_back({ {"type", "image"} });
                }
            }
            content.push_back({ {"type", "text"}, {"text", message["content"]} });
            messages.push_back({ {"role", message["role"]}, {"content", content} });
        }
        flm_prof::scope prof_template("app.template");
        templated_text = this->apply_chat_template(messages, input.tools, meta_info.continue_final_message);
    }
    else if (!meta_info.text_completion) { // a pure text, usually from the cli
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
    const auto prof_tokenize_start = flm_prof::now();
    std::vector<int> tokens_init = _encode_prompt(meta_info, input, templated_text);
    flm_prof::since("app.tokenize", prof_tokenize_start);
    const auto prof_expand_start = flm_prof::now();
    std::vector<int>& tokens = out.tokens;
    // Each picture's whole placeholder, <image_id> through its last </slice> / </image>: the
    // prompt cache must not split it, and the first prefill chunk must hold it whole.
    std::vector<prompt_media_t>& media = out.media;
    // Content of each VIEW of the pictures, over the full payload: the slot cache keys on these, and each
    // picture's media hash folds its views so a swapped image of the same geometry is not reused.
    std::vector<uint64_t>& image_hashes = out.image_hashes;
    if (!layouts.empty()) {
        auto* eng = reinterpret_cast<minicpm_v_4_7_q80_npu*>(this->lm_engine);
        image_hashes = prefix_image_hashes(image_payload, eng->MINICPM_V_PATCH_SIZE, eng->MINICPM_V_TEMPORAL_PATCH_SIZE);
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

    this->profiler_list[TKOEN_ENCODE_TIME].stop(tokens.size());
    flm_prof::since("app.expand", prof_expand_start, "tokens=" + std::to_string(tokens.size()));
    return true;
}

bool MiniCPM_V_Q80::insert(chat_meta_info_t& meta_info, lm_uniform_input_t& input, std::function<bool()> is_cancelled) {
    this->_shared_guard_poisoned();
    prepared_prompt prepared;
    if (!this->prepare_prompt(meta_info, input, prepared)) {
        return false;
    }
    std::vector<int>& tokens = prepared.tokens;
    minicpm_v_q80_image_payload_t& image_payload = prepared.image_payload;
    const std::vector<image_layout>& layouts = prepared.layouts;
    const std::vector<prompt_media_t>& media = prepared.media;
    const std::vector<uint64_t>& image_hashes = prepared.image_hashes;
    const bool single_turn_request = prepared.single_turn_request;

    // ---- prefix slots: resume from the longest saved prefix of this prompt ----
    // The generation prompt ends in "<think>\n" (2 tokens) or, with thinking off, "<think>\n\n</think>\n\n" (4): decode() feeds them,
    // so they are left out of what is saved. With thinking off the next turn renders the same 4 tokens, so
    // FLM_MINICPM_V_THINK_IN_PREFILL=1 prefills them instead. A continued message has no generation prompt.
    const size_t think_trim = held_back_think_tokens(meta_info.preserve_prompt_tokens(), this->enable_think);
    this->_validate_prompt_capacity(meta_info, tokens.size(), think_trim, input.requested_max_new_tokens);
    const bool slot_mode = this->_prefix_slot_mode(meta_info, tokens.size(), think_trim);
    size_t match_len = 0;
    std::vector<int> full_tokens;          // what this prompt leaves in the engine
    if (slot_mode) {
        full_tokens.assign(tokens.begin(), tokens.end() - think_trim);
        const auto prof_resume_start = flm_prof::now();
        match_len = this->_prefix_resume(this->prefix_cache_, full_tokens, image_hashes);
        flm_prof::since("app.prefix_resume", prof_resume_start, "match=" + std::to_string(match_len));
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

    // Leave the held-back generation prompt tail out of the prompt so the
    // checkpoint lands right after "<|im_start|>assistant\n"; decode() feeds it back.
    tokens.resize(tokens.size() - think_trim);

    // Prompt-cache aware image alignment: _shared_insert skips the part of `tokens`
    // the engine already holds, so the payload must lose exactly the pictures (all
    // of their views) inside that skip. _plan_reuse decides it with _shared_insert's
    // rule on _shared_insert's inputs: token_history after the restore / slot resume
    // above and `tokens` after the think trim. The pictures sit before the trimmed
    // generation prompt, so their spans still hold.
    const auto prof_plan_start = flm_prof::now();
    const prompt_reuse_t plan = this->_plan_reuse(tokens, media);
    {
        const size_t drop_pictures = plan.skipped_media[prompt_media_t::kImage];
        size_t drop_views = 0, drop_values = 0;
        for (size_t i = 0; i < drop_pictures; i++) {
            drop_views += (size_t)layouts[i].views;
            drop_values += layouts[i].values;
        }
        if (drop_pictures > 0) {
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
    flm_prof::since("app.plan_reuse", prof_plan_start);
    const int first_len_run = (int)plan.media_end;
    const bool has_images = !image_payload.images.empty();

    if (has_images && first_len_run > kMaxImagePrefillTokens) {
        this->_shared_after_inference_failure(false);
        throw ModelRequestError(400, true,
            "The pictures take " + std::to_string(first_len_run) + " prompt tokens; at most " +
            std::to_string(kMaxImagePrefillTokens) + " can be prefilled with them. Send fewer or smaller images/frames.",
            "invalid_request_error");
    }

    dump_prompt(tokens, image_payload);

    if (slot_mode) {
        // FLM_MINICPM_V_SKIP_IMAGE_SNAPSHOT (default 1): the end snapshot of a request with pictures and no earlier assistant turn could only serve a
        // later prompt that continues this exact one (an identical prompt is prefilled again anyway): skip it. The flag is read once.
        static const bool skip_image_snapshot = [] { const char* e = std::getenv("FLM_MINICPM_V_SKIP_IMAGE_SNAPSHOT"); return e == nullptr || std::atoi(e) != 0; }();
        this->prefix_cache_.skip_end_once = skip_image_snapshot && single_turn_request && !layouts.empty();
        try {
            flm_prof::scope prof_prefix_insert("app.prefix_insert");
            return this->_prefix_insert(this->prefix_cache_, meta_info, tokens, full_tokens, image_hashes, match_len, "<|im_start|>user",
                                        has_images ? static_cast<void*>(&image_payload) : nullptr, first_len_run, is_cancelled,
                                        input.requested_max_new_tokens);
        } catch (const ModelRequestError&) {
            throw;
        } catch (...) {
            this->fail_inference();
        }
    }

    bool success = false;
    try {
        success = this->_shared_insert(meta_info, tokens, is_cancelled, has_images ? &image_payload : nullptr,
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

std::string MiniCPM_V_Q80::generate(chat_meta_info_t& meta_info, int length_limit, std::ostream& os, std::function<bool()> is_cancelled) {
    this->_shared_guard_poisoned();
    try {
        return this->decode(meta_info, length_limit, os, std::move(is_cancelled));
    } catch (const ModelRequestError&) {
        throw;
    } catch (...) {
        this->fail_inference();
    }
}

std::string MiniCPM_V_Q80::decode(chat_meta_info_t& meta_info, int length_limit, std::ostream& os, std::function<bool()> is_cancelled) {
    std::string result;
    assert(this->last_token != -1);
    stop_reason_t reason = EOT_DETECTED;

    this->profiler_list[DECODING_TIME].reset();
    this->profiler_list[TKOEN_DECODE_TIME].reset();
    // Some backends refuse to decode past a limit of their own, below MAX_L.
    const uint32_t decode_cap = this->decode_cap();

    // The tail of the generation prompt that insert() held back. A continued
    // message held nothing back: it goes on from the sample insert() made.
    const std::vector<int> think_prefix = held_back_think_tokens(meta_info.preserve_prompt_tokens(), this->enable_think) == 0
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
        const auto prof_think_start = flm_prof::now();
        y = this->lm_engine->forward(think_prefix[i]);
        flm_prof::since("app.think_fwd", prof_think_start);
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
    const auto prof_first_sample_start = flm_prof::now();
    int sampled_token = think_prefix.empty() ? this->last_token : this->_sample(y, meta_info);
    flm_prof::since("app.first_sample", prof_first_sample_start);

    while (true) {
        const auto prof_detok_start = flm_prof::now();
        this->profiler_list[TKOEN_DECODE_TIME].start();
        if (this->is_normal_token(sampled_token)){ // filter out special tokens
            std::string token_str = this->tokenizer->run_time_decoder(sampled_token);
            os << token_str << std::flush;
            result += token_str;
        }
        this->profiler_list[TKOEN_DECODE_TIME].stop(1);
        const auto prof_detok_end = flm_prof::now();
        this->token_history.push_back(sampled_token);
        meta_info.generated_tokens++;

        if (this->is_eos(sampled_token)){
            // Keep the kv cache aligned with token_history for a following turn.
            if (this->forward_on_eos &&
                (!this->backend_ || this->backend_->forwards_past_eos()) &&
                this->total_tokens < decode_cap) {
                flm_prof::scope prof_eos("app.eos_fwd");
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

        const auto prof_forward_start = flm_prof::now();
        this->profiler_list[DECODING_TIME].start();
        y = this->lm_engine->forward(sampled_token);
        this->profiler_list[DECODING_TIME].stop(1);
        this->total_tokens++;
        const auto prof_forward_end = flm_prof::now();

        this->profiler_list[SAMPLING_TIME].start();
        sampled_token = this->_sample(y, meta_info);
        this->profiler_list[SAMPLING_TIME].stop(1);
        if (flm_prof::on()) {
            const auto prof_sample_end = flm_prof::now();
            flm_prof::emit("app.tok", flm_prof::ms_between(prof_detok_start, prof_sample_end),
                           "detok=" + std::to_string(flm_prof::ms_between(prof_detok_start, prof_detok_end)) +
                           " gap=" + std::to_string(flm_prof::ms_between(prof_detok_end, prof_forward_start)) +
                           " fwd=" + std::to_string(flm_prof::ms_between(prof_forward_start, prof_forward_end)) +
                           " sample=" + std::to_string(flm_prof::ms_between(prof_forward_end, prof_sample_end)));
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
    if (this->log_raw_output) {
        this->print_raw_output(result);
    }
    return result;
}

std::string MiniCPM_V_Q80::generate_with_prompt(chat_meta_info_t& meta_info, lm_uniform_input_t& input, int length_limit, std::ostream& os) {
    if (!this->insert(meta_info, input)) {
        return "";
    }
    // Not _shared_generate: insert() held back the think prefix, which only
    // decode() knows to feed.
    return this->generate(meta_info, length_limit, os);
}

bool MiniCPM_V_Q80::batch_prepare(chat_meta_info_t& meta_info, lm_uniform_input_t& input, minicpm_v_q80_batch::job& job) {
    this->_shared_guard_poisoned();
    prepared_prompt prepared;
    if (!this->prepare_prompt(meta_info, input, prepared)) {
        return false;
    }
    std::vector<int>& tokens = prepared.tokens;
    // insert()'s cut: decode feeds the held-back generation-prompt tail
    const size_t think_trim = held_back_think_tokens(meta_info.preserve_prompt_tokens(), this->enable_think);
    if (tokens.size() <= think_trim) {
        meta_info.error_message = "The prompt is empty";
        meta_info.error_code = 400;
        return false;
    }
    tokens.resize(tokens.size() - think_trim);

    // a slot starts empty: the plan reuses nothing and only says where the pictures end (insert()'s first_len_run)
    const std::vector<prompt_media_t> no_history_media;
    const prompt_reuse_t plan = plan_prompt_reuse({}, tokens, prepared.media, &no_history_media);
    const int first_len_run = (int)plan.media_end;
    const bool has_images = !prepared.image_payload.images.empty();
    if (has_images && first_len_run > kMaxImagePrefillTokens) {
        throw ModelRequestError(400, true,
            "The pictures take " + std::to_string(first_len_run) + " prompt tokens; at most " +
            std::to_string(kMaxImagePrefillTokens) + " can be prefilled with them. Send fewer or smaller images/frames.",
            "invalid_request_error");
    }
    // _shared_insert's checks, in its order
    this->_shared_validate_capacity(tokens.size(), input.requested_max_new_tokens);
    this->_begin_turn(meta_info, tokens);
    if (tokens.size() >= this->MAX_L) {
        meta_info.error_message = "Prompt does not fit in the context window: " + std::to_string(tokens.size()) +
                                  " new prompt tokens on top of the 0 already held exceed the context length of " +
                                  std::to_string(this->MAX_L) + " tokens";
        meta_info.error_code = 400;
        return false;
    }
    meta_info.prompt_tokens = (int)tokens.size();
    meta_info.cached_prompt_tokens = 0;
    dump_prompt(tokens, prepared.image_payload);

    // _chunked_insert's test hook, decided here: the tokenizer is only used under the host lock
    static const std::string prefill_fault = [] {
        const char* v = std::getenv("FLM_TEST_PREFILL_FAULT");
        return std::string(v != nullptr ? v : "");
    }();
    if (!prefill_fault.empty() && this->tokenizer->decode(tokens).find("FLM_TEST_PREFILL_FAULT") != std::string::npos) {
        job.fault = prefill_fault;
    }

    job.think_prefix = think_trim == 0
        ? std::vector<int>{}
        : this->enable_think
        ? std::vector<int>{ think_start_id, 198 }                     // <think>\n
        : std::vector<int>{ think_start_id, 271, think_end_id, 271 }; // <think>\n\n</think>\n\n
    job.echo_think = this->enable_think && !job.think_prefix.empty();
    job.tokens = std::move(tokens);
    job.payload = std::move(prepared.image_payload);
    job.has_payload = has_images;
    job.first_len_run = has_images ? first_len_run : 0;
    job.views = (int)job.payload.images.size();
    job.max_prefill_len = meta_info.max_prefill_len;
    // this request's sampling settings, with the empty penalty window a cold start gives (_clear_live_context)
    job.sampler = *this->sampler;
    job.sampler.reset_penalties();
    return true;
}
