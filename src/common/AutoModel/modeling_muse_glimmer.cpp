// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file modeling_muse_glimmer.cpp
/// \brief MuseGlimmer class
/// \author FastFlowLM Team
/// \date 2026-12-18
/// \note Muse Glimmer 1.5: recipient-addressed messages (<|start|>assistant to=R<|message|>..), atem XML tool
///       calls, a "Reasoning strength" line in the system message. A turn ends on <|eot|> (or <|end_of_text|>),
///       both in eos_token_id; <|eom|> ends a message, not the turn. The prompt ends with "<|start|>assistant",
///       which the next turn renders the same way, so the whole prompt can be saved.
///       Images and videos: the template renders one placeholder per part, the processor's markers and timestamps
///       go around it (muse_glimmer_media.hpp), each placeholder becomes its cells, and the pixels go to the engine's
///       tower in the prefill payload.

#include "AutoModel/modeling_muse_glimmer.hpp"
#include "AutoModel/reasoning_effort_levels.hpp"
#include "models/muse_glimmer/flm/aie2p/muse_glimmer_npu.hpp"
#include "utils/utils.hpp"
#include "metrices.hpp"
#include "base64.hpp"
#include "prefix_slot_cache.hpp"
#include "prompt_reuse.hpp"

#include <algorithm>
#include <cassert>
#include <cctype>
#include <cstdlib>
#include <cstring>

namespace {

static_assert(muse_glimmer_npu::image_token_id == 200092, "<|patch|>");
static_assert(muse_glimmer_npu::video_token_id == 200091, "<|video|>");

std::string lower(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return s;
}

int env_int(const char* name, int fallback) {
    const char* v = std::getenv(name);
    return (v && *v) ? std::atoi(v) : fallback;
}

/// content hash of an image: its size and its pixels (0 is "not hashed", so never 0)
uint64_t image_hash(const image_data_t& im) {
    const uint64_t seed = 0xcbf29ce484222325ull ^ (static_cast<uint64_t>(im.height) << 32 | static_cast<uint64_t>(im.width));
    const uint64_t h = prefix_hash_bytes(im.pixels.data(), static_cast<size_t>(im.height) * im.width * 3, seed);
    return h != 0 ? h : 1;
}

/// content hash of a video: its size, its frames and their source indices and rate
uint64_t video_hash(const flm::muse_media::sampled_video_t& v) {
    uint64_t h = 0x9e3779b97f4a7c15ull ^ (static_cast<uint64_t>(v.height) << 32 | static_cast<uint64_t>(v.width));
    h = prefix_hash_bytes(v.indices.data(), v.indices.size() * sizeof(int), h);
    h = prefix_hash_bytes(&v.fps, sizeof(v.fps), h);
    for (const auto& frame : v.frames) h = prefix_hash_bytes(frame.data(), frame.size(), h);
    return h != 0 ? h : 1;
}

}  // namespace

/************              Muse Glimmer family            **************/
MuseGlimmer::MuseGlimmer(flm_rt::device* npu_device_inst) : AutoModel(npu_device_inst, "MuseGlimmer") {}

void MuseGlimmer::load_model(std::string model_path, json model_info, int default_context_length, bool enable_preemption, const std::string& backend) {
    this->_shared_load_backend(model_path, model_info, default_context_length, enable_preemption, backend);
    this->_shared_setup_tokenizer(model_path);
    this->sampler.reset();

    // generation_config.json: temperature 1.0, top_p 0.95, top_k 64
    sampler_config config;
    config.top_k = 64;
    config.top_p = 0.95f;
    config.min_p = 0.0f;
    config.temperature = 1.0f;
    config.rep_penalty = 1.0f;
    this->set_sampler(config);
    for (size_t i = 0; i < PROFILER_TYPE_NUM; i++) {
        this->profiler_list[i].reset();
    }
    this->image_max_tokens_ = std::clamp(env_int("FLM_MUSE_IMAGE_MAX_TOKENS", 0), 0, muse_glimmer_npu::max_image_tokens);
    this->video_max_frames_ = std::clamp(env_int("FLM_MUSE_VIDEO_MAX_FRAMES", flm::muse_media::kDefaultVideoMaxFrames), 2,
                                         flm::muse_media::kMaxVideoFrames);
    if (auto* engine = dynamic_cast<muse_glimmer_npu*>(this->lm_engine)) {
        if (engine->has_vision_tower()) {
            header_print("FLM", "image and video input: on (vision_weight.q4nx; at most "
                                << (this->image_max_tokens_ ? this->image_max_tokens_ : muse_glimmer_npu::default_image_tokens)
                                << " tokens per image, " << this->video_max_frames_ << " frames per video)");
        }
    }
    // the slot cache tells images apart by their hashes, one per run of <|patch|>; a prompt with a video does not
    // use the slots (insert)
    // a speculative block is committed up to and including its first stop token (muse-glimmer1.5-dflash2:30b)
    if (auto* engine = dynamic_cast<muse_glimmer_npu*>(this->lm_engine)) engine->set_stop_tokens(this->eos_token_ids);
    this->_prefix_attach(this->lm_engine, muse_glimmer_npu_state_api(this->lm_engine), muse_glimmer_npu::image_token_id);
}

bool MuseGlimmer::load_image(const std::string& source, bool base64, image_data_t& out) {
    const bool ok = base64 ? this->image_reader_.load_image_base64(source, out) : this->image_reader_.load_image(source, out);
    return ok && out.width > 0 && out.height > 0;
}

flm::muse_media::sampled_video_t MuseGlimmer::load_video(const nlohmann::ordered_json& value, size_t index) {
    using flm::muse_media::sampled_video_t;
    const std::string where = "videos[" + std::to_string(index) + "]: ";
    auto refuse = [&](int code, const std::string& why) {
        return ModelRequestError(code, false, where + why, "invalid_request_error");
    };
    sampled_video_t out;

    // a frame list: [data URLs] or {"frames": [data URLs]}, read as a clip at 2 frames per second
    const nlohmann::ordered_json* frames = nullptr;
    if (value.is_array()) frames = &value;
    else if (value.is_object() && value.contains("frames") && value["frames"].is_array()) frames = &value["frames"];
    if (frames) {
        if (frames->empty()) throw refuse(400, "a video given as frames needs at least one frame");
        const std::vector<int> keep = flm::muse_media::frame_list_indices(static_cast<long long>(frames->size()),
                                                                           this->video_max_frames_);
        for (int i : keep) {
            const auto& f = (*frames)[static_cast<size_t>(i)];
            image_data_t rgb;
            if (!f.is_string() || !this->load_image(f.get<std::string>(), true, rgb)) {
                throw refuse(400, "frames[" + std::to_string(i) + "] is not a PNG, JPEG or WebP data URL");
            }
            if (out.frames.empty()) {
                out.width = rgb.width;
                out.height = rgb.height;
            } else if (rgb.width != out.width || rgb.height != out.height) {
                this->image_reader_.recycle(rgb);
                throw refuse(400, "all frames of a video must have the same size");
            }
            out.frames.emplace_back(rgb.pixels.data(), rgb.pixels.data() + static_cast<size_t>(rgb.width) * rgb.height * 3);
            out.indices.push_back(i);
            this->image_reader_.recycle(rgb);
        }
        out.fps = flm::muse_media::kVideoSampleFps;
        if (out.frames.size() % 2) {
            out.frames.push_back(out.frames.back());
            out.indices.push_back(out.indices.back());
        }
        return out;
    }

    // an encoded video: data:video/<mp4|webm|quicktime|x-matroska>;base64,.. or data:image/gif;base64,..
    if (!value.is_string()) throw refuse(400, "a video is a data:video/...;base64 URL or a list of image data URLs");
    const std::string& url = value.get_ref<const std::string&>();
    const size_t comma = url.find(',');
    if (lower(url.substr(0, 5)) != "data:" || comma == std::string::npos) {
        throw refuse(400, "send the video inline as a data:video/...;base64 URL");
    }
    const std::string header = lower(url.substr(5, comma - 5));
    const std::string type = header.substr(0, header.find(';'));
    if (type != "video/mp4" && type != "video/webm" && type != "video/quicktime" && type != "video/x-matroska" &&
        type != "image/gif") {
        throw refuse(400, "video data URLs take the types video/mp4, video/webm, video/quicktime, video/x-matroska "
                          "and image/gif, got '" + type + "'");
    }
    if (header.size() < 7 || header.compare(header.size() - 7, 7, ";base64") != 0) {
        throw refuse(400, "the video data URL must be base64 (data:" + type + ";base64,...)");
    }
    if (static_cast<long long>(url.size() - comma - 1) / 4 * 3 > flm::d3::video::MAX_VIDEO_BYTES) {
        throw refuse(400, "the video holds over " + std::to_string(flm::d3::video::MAX_VIDEO_BYTES) + " bytes");
    }
    std::string bytes;
    try {
        bytes = base64::from_base64(std::string_view(url).substr(comma + 1));
    } catch (const std::exception&) {
        throw refuse(400, "the video data is not valid base64");
    }
    if (!this->video_backend_) this->video_backend_ = flm::d3::video::make_ffmpeg_backend();
    std::string why;
    if (!this->video_backend_->available(&why)) throw refuse(422, flm::d3::video::backend_unavailable_message(why));
    std::string error;
    std::unique_ptr<flm::d3::video::FrameReader> reader = this->video_backend_->open(bytes, &error);
    if (!reader) throw refuse(400, error.empty() ? "the video could not be opened" : error);
    const long long total = reader->info().total;
    auto reopen = [&]() {
        std::string again_error;
        return this->video_backend_->open(bytes, &again_error);
    };
    if (!flm::muse_media::read_video(*reader, reopen, this->video_max_frames_, flm::d3::video::MAX_VIDEO_SOURCE_PIXELS,
                                     out, error)) {
        throw refuse(400, error);
    }
    header_print("FLM", "Video " << index << ": " << out.width << "x" << out.height << ", " << out.frames.size()
                        << " frames of " << total << " at " << out.fps << " fps");
    return out;
}

std::string MuseGlimmer::apply_chat_template(nlohmann::ordered_json& messages, nlohmann::ordered_json tools, bool continue_final_message) {
    minja::chat_template_inputs inputs;
    minja::chat_template_options opt;
    // the template renders tool results itself (<|start|>tool f<|message|><tool_output name="f">..)
    opt.polyfill_tool_responses = false;
    inputs.messages = messages;
    inputs.extra_context = this->extra_context;
    inputs.extra_context["reasoning_effort"] = this->reasoning_effort;
    if (!tools.empty() && this->tools_enabled())
        inputs.tools = tools;
    return this->_render_chat_template(inputs, continue_final_message, opt);
}

bool MuseGlimmer::configure_parameter(std::string parameter_name, const std::any& value) {
    if (parameter_name == "reasoning_effort") {
        try {
            const auto level = flm::muse_reasoning_effort(std::any_cast<std::string>(value));
            if (!level) {
                header_print("WARNING", "Reasoning effort must be none, minimal, low, medium, high, xhigh or max!");
                return true;
            }
            this->reasoning_effort = *level;
            return true;
        } catch (const std::bad_any_cast&) {
            return false;
        }
    }
    if (parameter_name == "enable_think") {
        try {
            // the model always reasons: "off" is its shortest reasoning
            if (!std::any_cast<bool>(value)) this->reasoning_effort = "low";
            return true;
        } catch (const std::bad_any_cast&) {
            return false;
        }
    }
    if (parameter_name == "toggle_think") {
        this->reasoning_effort = this->reasoning_effort == "low" ? "xhigh" : "low";
        header_print("FLM", "Reasoning effort: " << this->reasoning_effort);
        return true;
    }
    return this->AutoModel::configure_parameter(parameter_name, value);
}

bool MuseGlimmer::insert(chat_meta_info_t& meta_info, lm_uniform_input_t& input, std::function<bool()> is_cancelled) {
    if (input.messages.empty() && input.prompt.empty()) {
        header_print("WARNING", "No messages or prompt provided");
        return false;
    }
    // Without the tower an image or a video would template into placeholders nothing fills: drop it loudly instead.
    auto* engine = dynamic_cast<muse_glimmer_npu*>(this->lm_engine);
    const bool vision_ok = engine && engine->has_vision_tower();
    if (!vision_ok) {
        size_t dropped = input.images.size();
        for (const auto& item : input.messages) {
            for (const char* key : {"images", "videos"}) {
                if (item.contains(key) && item[key].is_array()) dropped += item[key].size();
            }
        }
        if (dropped) {
            header_print("WARNING", "Muse Glimmer is loaded without a vision tower (vision_weight.q4nx), ignoring "
                                    << dropped << " image(s) and video(s)");
        }
        input.images.clear();
        input.image_payload_types.clear();
    }
    if (!input.audios.empty()) {
        header_print("WARNING", "Muse Glimmer does not take audio, ignoring " << input.audios.size() << " audio input(s)");
        input.audios.clear();
        input.audio_payload_types.clear();
    }

    this->profiler_list[TKOEN_ENCODE_TIME].start();

    // Decode every image and video BEFORE templating: a failed one must never get a placeholder, or the payload falls
    // out of step with the prompt and one item's rows land in the next one's places.
    std::vector<image_data_t> images;
    std::vector<flm::muse_media::sampled_video_t> videos;
    struct recycle_guard {
        MuseGlimmer* self;
        std::vector<image_data_t>& images;
        ~recycle_guard() { for (auto& im : images) self->image_reader_.recycle(im); }
    } recycle{this, images};
    auto stage = [&](const std::string& source, bool base64) {
        image_data_t image;
        if (!this->load_image(source, base64, image)) return false;
        images.push_back(std::move(image));
        return true;
    };

    std::string templated_text;
    if (!input.messages.empty()) { // already formatted messages, usually from the REST API
        nlohmann::ordered_json messages = nlohmann::ordered_json::array();
        for (const auto& item : input.messages) {
            nlohmann::ordered_json entry = item;
            entry.erase("audios");
            entry.erase("images");
            entry.erase("videos");
            const bool has_images = item.contains("images") && item["images"].is_array() && !item["images"].empty();
            const bool has_videos = item.contains("videos") && item["videos"].is_array() && !item["videos"].empty();
            if (vision_ok && (has_images || has_videos)) {
                // content parts, the media first: the template renders an image part as <|patch|>, a video part as <|video|>
                nlohmann::ordered_json media = nlohmann::ordered_json::array();
                size_t staged = 0;
                if (has_images) {
                    for (const auto& img : item["images"]) {
                        if (!img.is_string() || !stage(img.get<std::string>(), true)) {
                            header_print("ERROR", "Skipping an image that failed to load");
                            continue;
                        }
                        staged++;
                    }
                }
                const nlohmann::ordered_json& text = item.contains("content") ? item["content"] : nlohmann::ordered_json("");
                // a tool result keeps its parts in order, with {"type": "image"} where its images go
                const bool placed = text.is_array() && staged > 0 &&
                    static_cast<size_t>(std::count_if(text.begin(), text.end(), [](const nlohmann::ordered_json& p) {
                        return p.is_object() && p.value("type", "") == "image";
                    })) == staged;
                if (!placed) {
                    for (size_t i = 0; i < staged; i++) media.push_back({ {"type", "image"} });
                }
                if (has_videos) {
                    for (const auto& v : item["videos"]) {
                        videos.push_back(this->load_video(v, videos.size()));
                        media.push_back({ {"type", "video"} });
                    }
                }
                if (text.is_array()) {
                    for (const auto& part : text) {
                        if (!placed && part.is_object() && part.value("type", "") == "image") continue;
                        media.push_back(part);
                    }
                } else if (text.is_string() && !text.get<std::string>().empty()) {
                    media.push_back({ {"type", "text"}, {"text", text} });
                }
                entry["content"] = media;
            }
            messages.push_back(entry);
        }
        input.messages = messages;
        templated_text = this->apply_chat_template(input.messages, input.tools, meta_info.continue_final_message);
    }
    else if (!meta_info.text_completion) { // a plain text prompt, usually from the CLI, with its /input images
        nlohmann::ordered_json content = nlohmann::ordered_json::array();
        for (const auto& source : input.images) {
            if (stage(source, false)) content.push_back({ {"type", "image"} });
            else header_print("ERROR", "Skipping an image that failed to load: " << source);
        }
        nlohmann::ordered_json messages = nlohmann::ordered_json::array();
        if (content.empty()) {
            messages.push_back({ {"role", "user"}, {"content", input.prompt} });
        } else {
            content.push_back({ {"type", "text"}, {"text", input.prompt} });
            messages.push_back({ {"role", "user"}, {"content", content} });
        }
        templated_text = this->apply_chat_template(messages);
    }

    // the processor's markers and timestamps around each placeholder
    std::vector<std::vector<double>> video_times;
    for (const auto& v : videos) video_times.push_back(v.times());
    if (!images.empty() || !videos.empty()) {
        std::string error;
        if (!flm::muse_media::expand_markup(templated_text, images.size(), video_times, error)) {
            header_print("ERROR", error << "; refusing to prefill");
            meta_info.error_message = error;
            meta_info.error_code = 500;
            this->profiler_list[TKOEN_ENCODE_TIME].stop(0);
            return false;
        }
    }
    std::vector<int> tokens_init = _encode_prompt(meta_info, input, templated_text);

    // one placeholder token per image / frame pair; the model wants one per cell
    constexpr int image_id = muse_glimmer_npu::image_token_id;
    constexpr int video_id = muse_glimmer_npu::video_token_id;
    std::vector<int> tokens;
    std::vector<size_t> image_token_counts, video_token_counts;   // per item, for the prompt-cache plan
    if (images.empty() && videos.empty()) {
        tokens = std::move(tokens_init);
    } else {
        std::vector<int> image_cells, pair_cells;
        for (const auto& im : images) {
            image_cells.push_back(muse_glimmer_npu::image_tokens_for(im.height, im.width, this->image_max_tokens_));
            image_token_counts.push_back(static_cast<size_t>(image_cells.back()));
        }
        for (const auto& v : videos) {
            int gh = 0, gw = 0;
            muse_glimmer_npu::video_grid_for(v.height, v.width, gh, gw);
            const size_t pairs = (v.frames.size() + 1) / 2;
            pair_cells.insert(pair_cells.end(), pairs, gh * gw);
            video_token_counts.push_back(pairs * static_cast<size_t>(gh * gw));
        }
        std::string error;
        if (!flm::muse_media::expand_tokens(tokens_init, image_id, image_cells, video_id, pair_cells, tokens, error)) {
            header_print("ERROR", error << "; refusing to prefill");
            meta_info.error_message = error;
            meta_info.error_code = 500;
            this->profiler_list[TKOEN_ENCODE_TIME].stop(tokens_init.size());
            return false;
        }
        size_t image_total = 0, video_total = 0;
        for (size_t n : image_token_counts) image_total += n;
        for (size_t n : video_token_counts) video_total += n;
        header_print("FLM", "Images: " << images.size() << " (" << image_total << " tokens), videos: " << videos.size()
                            << " (" << pair_cells.size() << " frame pairs, " << video_total << " tokens)");
    }
    this->profiler_list[TKOEN_ENCODE_TIME].stop(tokens.size());

    // Content of each image and video: the tokens of an item only depend on its size (and a video's timestamps), so
    // the slot cache and the prompt cache tell same-size pictures apart by these.
    std::vector<uint64_t> image_hashes, video_hashes;
    for (const auto& im : images) image_hashes.push_back(image_hash(im));
    for (const auto& v : videos) video_hashes.push_back(video_hash(v));

    // Prefix slots: the whole prompt is saved (trim 0); a user turn opens with "<|start|>user". The slots compare
    // the hash of every <|patch|> run they hold, but know nothing of videos: a prompt with a video goes the
    // single-context way, where plan_prompt_reuse checks every item's hash.
    this->_validate_prompt_capacity(meta_info, tokens.size(), 0, input.requested_max_new_tokens);
    const bool slot_mode = videos.empty() && this->_prefix_slot_mode(meta_info, tokens.size(), 0);
    size_t match_len = 0;
    std::vector<int> full_tokens;   // what this prompt leaves in the engine
    if (slot_mode) {
        full_tokens = tokens;
        match_len = this->_prefix_resume(this->prefix_cache_, full_tokens, image_hashes);
    } else {
        this->_prefix_legacy_path();   // the in-place path below moves the engine on without telling the cache
    }

    // Prompt cache: _shared_insert skips the part of the prompt the engine already holds; plan_prompt_reuse tells
    // both sides the same skip, so the items left in the payload are the ones on the rows that get prefilled.
    std::vector<prompt_media_t> media;
    prompt_media_from_counts(tokens, image_id, image_token_counts, prompt_media_t::kImage, media);
    for (size_t i = 0; i < media.size() && i < image_hashes.size(); i++) media[i].hash = image_hashes[i];
    const size_t first_video = media.size();
    prompt_media_from_counts(tokens, video_id, video_token_counts, prompt_media_t::kVideo, media);
    for (size_t i = first_video; i < media.size() && i - first_video < video_hashes.size(); i++) {
        media[i].hash = video_hashes[i - first_video];
    }
    const prompt_reuse_t plan = this->_plan_reuse(tokens, media);
    const size_t drop_images = std::min(plan.skipped_media[prompt_media_t::kImage], images.size());
    const size_t drop_videos = std::min(plan.skipped_media[prompt_media_t::kVideo], videos.size());

    std::vector<muse_glimmer_image_t> image_views;
    for (size_t i = drop_images; i < images.size(); i++) {
        muse_glimmer_image_t view;
        view.rgb = images[i].pixels.data();
        view.height = images[i].height;
        view.width = images[i].width;
        view.max_tokens = this->image_max_tokens_;
        image_views.push_back(view);
    }
    std::vector<std::vector<const uint8_t*>> frame_pointers;
    std::vector<muse_glimmer_video_t> video_views;
    for (size_t i = drop_videos; i < videos.size(); i++) {
        std::vector<const uint8_t*> pointers;
        for (const auto& frame : videos[i].frames) pointers.push_back(frame.data());
        frame_pointers.push_back(std::move(pointers));
    }
    for (size_t i = drop_videos; i < videos.size(); i++) {
        muse_glimmer_video_t view;
        view.frames = frame_pointers[i - drop_videos].data();
        view.num_frames = static_cast<int>(videos[i].frames.size());
        view.height = videos[i].height;
        view.width = videos[i].width;
        video_views.push_back(view);
    }
    muse_glimmer_payload_t payload;
    payload.images = image_views.data();
    payload.num_images = static_cast<int>(image_views.size());
    payload.videos = video_views.data();
    payload.num_videos = static_cast<int>(video_views.size());
    void* payload_ptr = (image_views.empty() && video_views.empty()) ? nullptr : static_cast<void*>(&payload);
    // one past the last media row that gets prefilled, relative to the skip (0 when none is)
    const int last_media_token_index = static_cast<int>(plan.media_end);

    if (slot_mode) {
        return this->_prefix_insert(this->prefix_cache_, meta_info, tokens, full_tokens, image_hashes, match_len, "<|start|>user",
                                    payload_ptr, last_media_token_index, is_cancelled);
    }
    if (payload_ptr) {
        return this->_shared_insert(meta_info, tokens, is_cancelled, payload_ptr, last_media_token_index);
    }
    return this->_shared_insert(meta_info, tokens, is_cancelled, nullptr);
}

std::string MuseGlimmer::generate(chat_meta_info_t& meta_info, int length_limit, std::ostream& os, std::function<bool()> is_cancelled) {
    auto* engine = dynamic_cast<muse_glimmer_npu*>(this->lm_engine);
    // FLM_DISABLE_SPECULATION=1 decodes one token at a time with the drafter loaded, to compare against plain
    // decoding (output, logprobs) on the same build
    const char* no_spec = std::getenv("FLM_DISABLE_SPECULATION");
    const bool disabled = no_spec != nullptr && no_spec[0] != '\0' && std::strcmp(no_spec, "0") != 0;
    if (engine == nullptr || disabled || !engine->supports_speculation()) {
        return this->_shared_generate(meta_info, length_limit, os, is_cancelled);
    }
    std::string result = this->_speculative_generate(meta_info, length_limit, os, is_cancelled);
    // A drafter that drafts badly costs only speed (verify overrides every rejected draft), so say how it did.
    // Counted since the session started (clear_context()).
    if (engine->speculation_cycles() > 0) {
        if (!this->log_raw_output) std::cout << std::endl;
        header_print("FLM", engine->speculation_stats() + ".");
    }
    return result;
}

std::string MuseGlimmer::_speculative_generate(chat_meta_info_t& meta_info, int length_limit, std::ostream& os,
                                         std::function<bool()> is_cancelled) {
    auto* engine = static_cast<muse_glimmer_npu*>(this->lm_engine);   // generate() checked the type
    if (!this->sampler) throw std::runtime_error("speculation needs a sampler");
    std::string result;
    assert(this->last_token != -1);
    stop_reason_t reason = EOT_DETECTED;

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
        muse_glimmer_npu* engine = nullptr;
        ~chooser_guard() { if (this->engine) this->engine->set_speculation_chooser({}); }
    } guard;
    if (!greedy || penalties || meta_info.constraint) {
        // The engine asks rows in order and stops asking after the first token that differs from its draft or is a
        // stop token, so the chooser sees exactly the committed tokens. An exception out of _sample_row() goes
        // through the engine, which cuts the whole block back before rethrowing it. The constraint is read on every
        // row: under ignore_eos an EOS-only grammar drops it.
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

    int last_sampled_token = this->last_token;
    this->token_history.push_back(this->last_token);
    // the sample insert() took is the reply's first token, and counts toward the limit
    meta_info.generated_tokens++;
    if (this->is_normal_token(last_sampled_token) && last_sampled_token != -1) {
        std::string token_str = this->token_text(last_sampled_token);
        result += token_str;
        os << token_str << std::flush;
    }
    if (this->is_eos(last_sampled_token) && !meta_info.ignore_eos) {
        // Sampled from the prefill, so no engine has run it.
        this->token_history.pop_back();
        meta_info.stop_reason = reason;
        return result;
    }
    this->profiler_list[DECODING_TIME].reset();
    this->profiler_list[TKOEN_DECODE_TIME].reset();
    const uint32_t decode_cap = this->decode_cap();

    // Commit one token as _shared_generate does: stream it, record it, test the stops. A speculative block ends at
    // its first stop token (the engine has the eos list), so an eos out of a block is its last token, the one a block
    // leaves without a K/V row, and the forward() below gives it its row as in the plain loop.
    auto consume = [&](int token) -> bool {
        this->total_tokens++;
        last_sampled_token = token;
        this->profiler_list[TKOEN_DECODE_TIME].start();
        if (this->is_normal_token(token)) {   // filter out special tokens
            std::string token_str = this->token_text(token);
            os << token_str << std::flush;
            result += token_str;
        }
        this->profiler_list[TKOEN_DECODE_TIME].stop(1);
        this->token_history.push_back(token);
        if (this->is_eos(token) && !meta_info.ignore_eos) {
            meta_info.generated_tokens++;
            if (this->forward_on_eos && this->total_tokens < decode_cap &&
                (!this->backend_ || this->backend_->forwards_past_eos())) {
                this->lm_engine->forward(token);
                this->total_tokens++;
            } else {
                // The engine never ran it, so the next prompt has to carry it.
                this->token_history.pop_back();
            }
            return false;
        }
        meta_info.generated_tokens++;
        if ((length_limit > 0) && (meta_info.generated_tokens >= length_limit)) {
            reason = MAX_LENGTH_REACHED;
            return false;
        }
        return true;
    };

    if (this->total_tokens >= decode_cap) {
        header_print("WARNING", "Max length reached, stopping generation...");
        reason = MAX_LENGTH_REACHED;
    }
    else if ((length_limit > 0) && (meta_info.generated_tokens >= length_limit)) {
        reason = MAX_LENGTH_REACHED;
    }
    else while (true) {
        if (this->total_tokens >= decode_cap) {
            reason = MAX_LENGTH_REACHED;
            break;
        }
        if (is_cancelled()) {
            reason = CANCEL_DETECTED;
            break;
        }
        // A block of n tokens has its first n - 1 in the caches already, so it must end within the length limit and
        // the context: size it to the tokens left, and decode the last one plainly.
        const int tokens_left = std::min<int>(
            (length_limit > 0) ? length_limit - meta_info.generated_tokens : SPEC_MAX_DRAFT + 1,
            static_cast<int>(decode_cap - this->total_tokens));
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
            // charged to the tokens out of it, so tok/s stays comparable with plain decoding; a declined step's token is
            // the forward() below, which counts it
            this->profiler_list[DECODING_TIME].stop(accepted.size());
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
                // Asked once per block: the block's tokens are in the caches already, so it cannot end inside one.
                if (this->_stop_generation(meta_info)) {
                    reason = MAX_LENGTH_REACHED;
                    break;
                }
                continue;
            }
            // Empty: the engine declined this step (no room for 8 more rows under the context length, or its guard found
            // the drafts accepted too rarely to beat plain decoding); decode plainly.
        }

        this->profiler_list[DECODING_TIME].start();
        buffer<bf16> y = this->lm_engine->forward(last_sampled_token);
        this->profiler_list[DECODING_TIME].stop(1);

        this->profiler_list[SAMPLING_TIME].start();
        int sampled_token = this->_sample(y, meta_info);
        this->profiler_list[SAMPLING_TIME].stop(1);

        if (!consume(sampled_token)) break;
        if (this->_stop_generation(meta_info)) {
            reason = MAX_LENGTH_REACHED;
            break;
        }
    }
    meta_info.decoding_duration = (uint64_t)(time_utils::cast_to_us(this->profiler_list[DECODING_TIME].get_total_time()).first) * 1e3;
    meta_info.stop_reason = reason;
    if (reason != EOT_DETECTED) {
        // Cut short after sampling its last token: no engine has run that one, so the next prompt has to carry it.
        this->token_history.pop_back();
    }
    if (reason == MAX_LENGTH_REACHED && this->total_tokens >= decode_cap) {
        header_print("WARNING", "Max length reached, stopping generation...");
    }
    if (this->log_raw_output) {
        std::cout << std::endl;
        this->print_raw_output(result);
    }
    return result;
}

std::string MuseGlimmer::show_profile() {
    std::string ss = this->AutoModel::show_profile();
    // Decoding has phases with unrelated costs (extend, draft, verify, commit) inside one speculate() call; the engine
    // times them. Empty before the first cycle, so the plain tag's profile is unchanged.
    if (auto* engine = dynamic_cast<muse_glimmer_npu*>(this->lm_engine)) ss += engine->speculation_timing();
    return ss;
}

void MuseGlimmer::clear_context() {
    this->AutoModel::clear_context();
    // The engine counts cycles since it was loaded; a session is the runtime's notion, so the reset is here.
    if (auto* engine = dynamic_cast<muse_glimmer_npu*>(this->lm_engine)) engine->reset_speculation_stats();
}

std::string MuseGlimmer::generate_with_prompt(chat_meta_info_t& meta_info, lm_uniform_input_t& input, int length_limit, std::ostream& os) {
    if (!this->insert(meta_info, input)) {
        return "";
    }
    return this->generate(meta_info, length_limit, os);
}
