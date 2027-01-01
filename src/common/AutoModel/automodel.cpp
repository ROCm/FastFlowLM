/// \file automodel.cpp
/// \brief automodel class
/// \author FastFlowLM Team
/// \date 2025-09-01
/// \version 0.9.24
/// \note This is a source file for the auto_model class

#include "AutoModel/automodel.hpp"
#include "AutoModel/context_length.hpp"
#include "route/auto_route.hpp"
#include "tokenizer/special_token_ids.hpp"
#include "modules/top_k.hpp"
#include "chat/chat_continue.hpp"
#include "npu_utils/npu_utils.hpp"
#include "utils/npu_platform.hpp"
#include "utils/flm_profile.hpp"

#include <filesystem>
#include <utility>
#include <fstream>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace {

/// \brief the context length a model should actually be loaded with
/// \param model_info the catalog entry
/// \param default_context_length the --ctx-len value, or -1 when not given
/// \return the resolved length
/// \note Single-turn models -- dedicated translation models, say -- do not
///       support an arbitrary override, so they always get their own default.
int resolve_context_length(const nlohmann::ordered_json& model_info,
                           int default_context_length) {
    if (default_context_length == -1) {
        return model_info["default_context_length"].get<int>();
    }
    if (flm::is_single_turn(model_info)) {
        const int fixed_length = model_info["default_context_length"].get<int>();
        header_print("FLM", "Single-turn model, context length fixed at " + std::to_string(fixed_length) + " tokens");
        return fixed_length;
    }
    // the same rule GET /v1/models reports the context by
    return static_cast<int>(flm::context_length_for(model_info, default_context_length));
}

}  // namespace

AutoModel::AutoModel(flm_rt::device* npu_device_inst, std::string current_model) {
    this->npu_device_inst = npu_device_inst;
    this->current_model = current_model;
    this->total_tokens = 0;
    this->profiler_list.resize(PROFILER_TYPE_NUM);
    for (size_t i = 0; i < PROFILER_TYPE_NUM; i++) {
        this->profiler_list[i] = profiler();
    }
    this->last_prefill_time = { 0, "us" };
    this->token_history.reserve(MAX_L);
}

AutoModel::~AutoModel() {
    // Members go in reverse declaration order, which would free npu -- the
    // xclbins and their hardware contexts -- before backend_, whose engine
    // holds apps pointing into those contexts. Tear down in the order
    // _shared_load_backend does: the engine first.
    this->lm_engine = nullptr;
    this->backend_.reset();
    this->npu.reset();
}


std::string AutoModel::get_current_model() {
    return this->current_model;
}

/// \brief Setup the tokenizer
/// \note The function will setup the tokenizer
nlohmann::json AutoModel::_shared_setup_tokenizer(std::string model_path) {
    // load tokenizer configurations
    #ifdef _WIN32
    std::string tokenizer_config_path = model_path + "\\tokenizer_config.json";
    #else
    std::string tokenizer_config_path = model_path + "/tokenizer_config.json";
    #endif
    std::ifstream fs_config(tokenizer_config_path, std::ios::in | std::ios::binary);
    if (fs_config.fail()) {
        std::cerr << "Cannot open " << tokenizer_config_path << std::endl;
        exit(1);
    }
    std::string data_config;
    fs_config.seekg(0, std::ios::end);
    size_t size_config = static_cast<size_t>(fs_config.tellg());
    fs_config.seekg(0, std::ios::beg);
    data_config.resize(size_config);
    fs_config.read(data_config.data(), size_config);
    fs_config.close();
    auto tokenizer_config = nlohmann::json::parse(data_config);
    // check if bos_token is null
    if (tokenizer_config["bos_token"].is_null()) {
        this->has_bos_token = false;
    }
    else {
        this->has_bos_token = true;
    }
    // Older Gemma and Llama packages can omit add_bos_token. An explicit false wins.
    const auto& bos = tokenizer_config["bos_token"];
    const auto policy = tokenizer_config.find("add_bos_token");
    add_completion_bos_ = has_bos_token && (policy != tokenizer_config.end() && policy->is_boolean()
        ? policy->get<bool>() : bos == "<bos>" || bos == "<|begin_of_text|>");
    // load chat template
    //check if chat_template.jinja exists
    #ifdef _WIN32
    std::string chat_template_path = model_path + "\\chat_template.jinja";
    #else
    std::string chat_template_path = model_path + "/chat_template.jinja";
    #endif
    if (std::filesystem::exists(chat_template_path) == false) {
        // no jinja file exist, see if chat_template in tokenizer_config.json
        if (tokenizer_config.find("chat_template") == tokenizer_config.end()) {
            header_print("ERROR", "No template file found and no chat_template in tokenizer_config.json");
            exit(1);
        }
    }
    else {
        std::ifstream fs_template(chat_template_path, std::ios::in | std::ios::binary);
        if (fs_template.fail()) {
            std::cerr << "Cannot open " << chat_template_path << std::endl;
            exit(1);
        }
        std::string chat_template;
        fs_template.seekg(0, std::ios::end);
        size_t size_template = static_cast<size_t>(fs_template.tellg());
        fs_template.seekg(0, std::ios::beg);
        chat_template.resize(size_template);
        fs_template.read(chat_template.data(), size_template);
        fs_template.close();
        // overwrite chat_template in tokenizer_config.json
        tokenizer_config["chat_template"] = chat_template;
    }
    
    if (tokenizer_config["eos_token"].is_null()) {
        header_print("ERROR", "eos_token is null in tokenizer_config.json");
        exit(1);
    }
    auto& template_source = tokenizer_config["chat_template"].get_ref<std::string&>();
    if (this->lm_config && this->lm_config->get<std::string>("model_type", "") == "qwen4_moe") {
        // Minja lacks Jinja's attribute sort. Positions already index the call IDs,
        // so visit them in order and preserve the arrival order of tied results.
        constexpr std::string_view sort_tool_results =
            "{%- set order.pending = order.pending | sort(attribute='position') -%}";
        const auto sort_start = template_source.find(sort_tool_results);
        if (sort_start != std::string::npos) {
            template_source.replace(sort_start, sort_tool_results.size(),
                R"jinja({%- set sorted = namespace(items=[]) -%}
{%- for position in range(order.call_ids | length) -%}
    {%- for item in order.pending -%}
        {%- if item.position == position -%}
            {%- set sorted.items = sorted.items + [item] -%}
        {%- endif -%}
    {%- endfor -%}
{%- endfor -%}
{%- set order.pending = sorted.items -%})jinja");
        }
    }

    this->chat_tmpl = std::make_unique<minja::chat_template>(
        template_source,
        this->has_bos_token ? tokenizer_config["bos_token"] : "",
        tokenizer_config["eos_token"]
    );

    if (this->has_bos_token) {
        // Some packages (Gemma 4) name bos_token but state no bos_token_id; a
        // backend that validated its package supplies the id.
        if (const auto forced = this->backend_ ? this->backend_->forced_bos_id()
                                               : std::nullopt) {
            this->bos_token_id = *forced;
        }
        else if (!tokenizer_config["bos_token_id"].is_number_integer()) {
            header_print("ERROR", "bos_token is set in tokenizer_config.json but bos_token_id is missing or not an integer");
            exit(1);
        }
        else {
            this->bos_token_id = this->_checked_bos_token_id(tokenizer_config);
        }
    }
    else {
        this->bos_token_id = -1;
    }
    this->eos_token = tokenizer_config["eos_token"].get<std::string>();
    // A backend that cross-validated its own package knows the stop ids better
    // than tokenizer_config.json does.
    if (const auto forced = this->backend_ ? this->backend_->forced_eos_ids()
                                           : std::nullopt) {
        this->eos_token_ids = *forced;
    } else {
        if (!tokenizer_config["eos_token_id"].is_array()) {
            header_print("ERROR", "eos_token_id is missing or not an array in tokenizer_config.json");
            exit(1);
        }
        for (auto& token : tokenizer_config["eos_token_id"]) {
            if (!token.is_number_integer()) {
                header_print("ERROR", "eos_token_id must be an array of integers in tokenizer_config.json");
                exit(1);
            }
            this->eos_token_ids.push_back(token.get<int>());
        }
    }
    this->user_system_prompt = "";
    this->extra_context["user_system_prompt"] = this->user_system_prompt;
    this->_detect_chat_format(template_source);
    return tokenizer_config;
}

int AutoModel::_checked_bos_token_id(const nlohmann::json& tokenizer_config) {
    const int configured = tokenizer_config["bos_token_id"].get<int>();
    if (!this->tokenizer) return configured;
    std::string warning;
    const int id = special_token_ids::checked_bos_id(
        tokenizer_config["bos_token"], configured,
        [this](const std::string& text) { return this->tokenizer->token_to_id(text); }, &warning);
    if (!warning.empty()) {
        header_print("WARNING", warning);
    }
    return id;
}

void AutoModel::_detect_chat_format(const std::string& template_src) {
    auto is_token = [this](const std::string& text) {
        std::vector<int> ids = this->tokenizer->encode(text);
        if (this->has_bos_token && !ids.empty() && ids.front() == this->bos_token_id) {
            ids.erase(ids.begin());
        }
        return ids.size() == 1;
    };
    this->chat_format = chat_format_detect(template_src, is_token);

    // markers that hand the turn to a tool end generation like eos does
    std::string stops;
    for (const std::string& marker : this->chat_format.extra_stops) {
        std::vector<int> ids = this->tokenizer->encode(marker);
        if (this->has_bos_token && !ids.empty() && ids.front() == this->bos_token_id) {
            ids.erase(ids.begin());
        }
        if (ids.size() != 1) {
            header_print("WARNING", "Stop marker " << marker << " is not a single token, generation will not stop on it");
            continue;
        }
        if (!this->is_eos(ids[0])) {
            this->eos_token_ids.push_back(ids[0]);
        }
        stops += " " + marker;
    }
    header_print("FLM", "Chat format: " << chat_format_name(this->chat_format.kind)
                 << (this->chat_format.has_reasoning() ? " with reasoning" : "")
                 << (stops.empty() ? "" : ", also stops at" + stops));
}


void AutoModel::_shared_load_model(std::string model_path, json model_info, int default_context_length, bool enable_preemption) {
    if (this->is_model_loaded && this->_shared_is_same_model(model_path, model_info)) {
        header_print("FLM", "Model already loaded: " << this->model_path);
        return;
    }
    const int context_length =
        resolve_context_length(model_info, default_context_length);
    this->_shared_initialize_model_state(
        std::move(model_path), std::move(model_info), context_length);
    this->_shared_initialize_legacy_npu(enable_preemption);
}

bool AutoModel::_shared_is_same_model(const std::string& model_path, const json& model_info) const {
    // A tag with a base_model loads from the base's folder, so the folder alone
    // does not tell it from the base tag: the draft package does.
    return this->model_path == model_path &&
           this->draft_model_path == model_info.value("draft_model_path", std::string());
}

void AutoModel::_shared_initialize_model_state(
    std::string model_path, json model_info, int context_length,
    const std::string& asset_root) {
    this->model_path = std::move(model_path);
    this->draft_model_path = model_info.value("draft_model_path", std::string());
    header_print("FLM", "Loading model: " << this->model_path);
    this->lm_config = std::make_unique<LM_Config>();
    this->lm_config->from_pretrained(this->model_path, asset_root);
    // A tag that shares another tag's weights but runs its own kernels (e.g. a flash tag) names the folder its xclbins
    // are in; the engine looks them up under lm_config->model_name, which is the weights folder's name otherwise.
    if (const std::string xclbin_folder = model_info.value("xclbin_folder", std::string()); !xclbin_folder.empty()) {
        this->lm_config->model_name = xclbin_folder;
    }
    if (!this->draft_model_path.empty()) {
        // The draft package's own config rides along in the config the engine reads;
        // the xclbins are looked up under the tag's own folder name (D16).
        this->lm_config->_json_config["draft_model_path"] = this->draft_model_path;
        std::ifstream draft_file(std::filesystem::path(this->draft_model_path) / "config.json");
        if (!draft_file.is_open()) {
            throw std::runtime_error("Cannot open " + this->draft_model_path + "/config.json");
        }
        this->lm_config->_json_config["draft_config"] = nlohmann::json::parse(draft_file);
        this->lm_config->model_name = model_info.value("xclbin_folder", this->lm_config->model_name);
        header_print("FLM", "Draft package: " << this->draft_model_path);
    }
    this->MAX_L = context_length;
    this->is_model_loaded = true;
    this->token_history.clear();
    this->token_history.reserve(this->MAX_L);
    this->tokenizer = std::make_unique<Tokenizer>(this->model_path);
    this->last_token = -1;
    this->total_tokens = 0;
}

void AutoModel::_shared_load_backend(std::string model_path, json model_info,
                                     int default_context_length,
                                     bool enable_preemption,
                                     const std::string& requested_backend,
                                     const nlohmann::json* tokenizer_config,
                                     bool initialize_host_frontend,
                                     const std::string& frontend_provider) {
    if (!model_info.contains("details") ||
        !model_info["details"].contains("family")) {
        throw std::runtime_error("Model entry has no details.family");
    }
    const std::string family = model_info["details"]["family"].get<std::string>();

    auto& registry = flm::backend::BackendRegistry::instance();
    const auto selection = flm::backend::resolve_model_backend(model_info, requested_backend);
    const std::string& id = selection.backend;
    const std::string& provider = selection.provider;

    // Same model on the same backend is a no-op; a different backend is a real
    // reload even when the path has not changed.
    if (this->is_model_loaded && this->_shared_is_same_model(model_path, model_info) &&
        this->backend_ && this->backend_->id() == id &&
        this->backend_provider_ == provider) {
        header_print("FLM", "Model already loaded: " << this->model_path);
        return;
    }

    const auto traits = registry.traits(family, id, provider);
    const std::string asset_root =
        registry.asset_root(family, id, provider);
    if (enable_preemption && !traits.supports_preemption) {
        throw std::invalid_argument(
            "Backend '" + id + "' does not support preemption");
    }
    const int context_length =
        resolve_context_length(model_info, default_context_length);
    const std::uint32_t model_cfg_limit =
        flm::read_model_max_context_length(std::filesystem::path(model_path));
    const std::uint32_t effective_limit =
        flm::backend::effective_context_limit(traits, model_cfg_limit);
    if (context_length < 1) {
        throw std::out_of_range(
            "Backend '" + id + "' context length " + std::to_string(context_length) +
            " must be >= 1");
    }
    if (effective_limit != 0 &&
        static_cast<std::uint32_t>(context_length) > effective_limit) {
        throw std::out_of_range(
            "Backend '" + id + "' context length " + std::to_string(context_length) +
            " must be in 1.." + std::to_string(effective_limit));
    }

    // Tear the old model down before building the new one: the engines hold
    // device memory, and a half-loaded model must never look loaded.
    this->backend_.reset();
    this->backend_provider_.clear();
    this->backend_traits_ = traits;
    this->effective_context_limit_ = effective_limit;
    this->lm_engine = nullptr;
    this->is_model_loaded = false;

    try {
        if (initialize_host_frontend) {
            this->_shared_initialize_model_state(
                std::move(model_path), model_info, context_length,
                asset_root);
        } else {
            this->model_path = std::move(model_path);
            header_print("FLM", "Loading model: " << this->model_path);
            this->MAX_L = context_length;
            this->is_model_loaded = true;
            this->token_history.clear();
            this->token_history.reserve(this->MAX_L);
            this->last_token = -1;
            this->total_tokens = 0;
            this->tokenizer.reset();
            this->lm_config.reset();
        }
        if (traits.needs_npu_xclbin) {
            this->_shared_initialize_legacy_npu(enable_preemption);
        } else {
            this->npu.reset();
            this->enable_preemption = enable_preemption;
        }

        flm::backend::BackendContext context;
        context.model_path = this->model_path;
        context.model_info = model_info;
        context.frontend_provider = frontend_provider;
        context.config = this->lm_config.get();
        context.npu = this->npu.get();
        context.device = this->npu_device_inst;
        context.context_length = static_cast<std::uint32_t>(context_length);
        context.enable_preemption = this->enable_preemption;
        context.tokenizer_config = tokenizer_config;
        context.prefix_slots = this->prefix_slots_arg_;
        context.prefix_cache_mb = this->prefix_cache_mb_arg_;

        this->backend_ = registry.create(family, id, provider, context);
        if (initialize_host_frontend && !this->backend_->supports_state()) {
            throw std::runtime_error(
                "Backend provider '" + provider + "' for '" + family + "/" +
                id + "' cannot drive the built-in frontend because it does "
                "not implement the STATE capability");
        }
        this->backend_provider_ = provider;
        this->lm_engine = &this->backend_->engine();
    } catch (...) {
        this->backend_.reset();
        this->backend_provider_.clear();
        this->lm_engine = nullptr;
        this->tokenizer.reset();
        this->sampler.reset();
        this->lm_config.reset();
        this->is_model_loaded = false;
        throw;
    }
    if (id == flm::backend::kOgaHipepBackendId) {
        header_print("FLM", "Backend: " << id << " (GPU)");
    }
}

void AutoModel::_shared_after_inference_failure(bool poisoned) {
    this->total_tokens = 0;
    this->last_token = -1;
    this->token_history.clear();
    this->checkpoint_his.clear();
    this->_forget_history_media();
    // A poisoned engine cannot be driven at all, not even to clear itself.
    if (!poisoned && this->lm_engine) {
        try { this->lm_engine->clear_context(); } catch (...) {}
    }
    if (this->sampler) this->sampler->reset_penalties();
}

void AutoModel::_shared_guard_poisoned() const {
    if (this->backend_ && this->backend_->poisoned()) {
        // Same condition as the throw in the frontend's inference-failure path,
        // so it says the same thing: one poisoned model must not be described
        // two ways depending on whether this is the request that broke it.
        throw ModelRequestError(500, true,
            "Backend '" + this->backend_->id() +
            "' failed; unload/reload is required because the model is poisoned");
    }
}

void AutoModel::_shared_initialize_legacy_npu(bool enable_preemption) {
    if (this->npu_device_inst == nullptr) {
        header_print("ERROR", "NPU device instance is nullptr");
        exit(1);
    }
    this->npu = std::make_unique<npu_xclbin_manager>(
        npu_device::device_npu2, this->npu_device_inst, enable_preemption);
    this->enable_preemption = enable_preemption;
}

std::string AutoModel::generate_with_prompt(
    chat_meta_info_t& meta_info,
    lm_uniform_input_t& input,
    int length_limit,
    std::ostream& os,
    std::function<bool()> is_cancelled) {
    if (!insert(meta_info, input, is_cancelled)) return {};
    return generate(meta_info, length_limit, os, std::move(is_cancelled));
}

size_t AutoModel::_prefix_resume(PrefixSlotCache& cache, const std::vector<int>& full_tokens, const std::vector<uint64_t>& image_hashes) {
    this->pending_prefix_forget_ = false;
    std::vector<int> matched;
    cache.begin_report();
    const auto prof_lookup_start = flm_prof::now();
    const PrefixSlotCache::resume_t resumed = cache.resume(full_tokens, image_hashes, matched);
    flm_prof::since("app.cache_lookup", prof_lookup_start, resumed.resumed ? "hit" : "miss");
    if (!resumed.resumed) {
        flm_prof::scope prof_cold("app.cold_start");
        this->_prefix_cold_start(cache);
        header_print("FLM", "No saved prefix matches: " << resumed.miss_reason << "; prefilling " << full_tokens.size() << " tokens");
        return 0;
    }
    this->total_tokens = resumed.match_len;
    this->token_history = std::move(matched);
    this->history_media_.reset(); // the slot was only taken if its images are the prompt's
    // a cold prompt starts with an empty penalty history (clear_context); resuming must too,
    // or the tokens of earlier requests change what this one generates
    this->sampler->reset_penalties();
    return resumed.match_len;
}

void AutoModel::_prefix_cold_start(PrefixSlotCache& cache) {
    this->_clear_live_context(); // zeroes the engine and the token history, not the slots
    cache.clear_live();          // the engine's rows hold nothing now
}

void AutoModel::_prefix_attach(void* engine, const flm_state_api* api, int image_token_id) {
    static const bool disabled = std::getenv("FLM_DISABLE_PREFIX_SLOTS") != nullptr;
    this->prefix_cache_.image_token_id = image_token_id;
    this->prefix_cache_.configure(this->prefix_cache_mb_arg_, this->prefix_slots_arg_, this->prefix_min_gain_arg_, this->prefix_min_boundary_arg_);
    if (disabled || engine == nullptr || api == nullptr) {
        this->prefix_cache_.attach(nullptr, nullptr);
        return;
    }
    this->prefix_cache_.attach(engine, api);
}

bool AutoModel::_prefix_slot_mode(const chat_meta_info_t& meta_info, size_t n_tokens, size_t trim) const {
    return this->prefix_cache_.enabled() && meta_info.restore_allowed && n_tokens > trim;
}

void AutoModel::_prefix_legacy_path() {
    if (this->prefix_cache_.enabled()) {
        // Defer forget_all() until after _shared_insert() validates capacity so a
        // rejected HTTP 400 on /api/chat, /api/generate, or /v1/completions never wipes saved slots.
        this->pending_prefix_forget_ = true;
    }
}

void AutoModel::_validate_prompt_capacity(const chat_meta_info_t& meta_info,
                                          std::size_t rendered_tokens,
                                          std::size_t trim_tokens,
                                          std::optional<int> requested) const {
    const auto effective_req = requested.has_value()
        ? requested : meta_info.requested_max_new_tokens;
    this->_shared_validate_capacity(
        rendered_tokens, effective_req, trim_tokens,
        this->generate_engine_lead(meta_info.preserve_prompt_tokens()));
}

bool AutoModel::_prefix_text_insert(chat_meta_info_t& meta_info, std::vector<int>& tokens, size_t trim, const std::string& boundary_marker,
                                    std::function<bool()> is_cancelled, std::optional<int> requested_max_new_tokens) {
    // Validate capacity BEFORE _prefix_resume() mutates or clears the live KV cache.
    this->_validate_prompt_capacity(meta_info, tokens.size(), trim, requested_max_new_tokens);
    // _shared_insert erases the part the engine already holds from `tokens`; the cache needs the whole prompt
    const std::vector<int> full_tokens(tokens.begin(), tokens.end() - trim);
    const size_t match_len = this->_prefix_resume(this->prefix_cache_, full_tokens, {});
    tokens.resize(tokens.size() - trim);
    return this->_prefix_insert(this->prefix_cache_, meta_info, tokens, full_tokens, {}, match_len, boundary_marker, nullptr, 0, std::move(is_cancelled),
                                requested_max_new_tokens);
}

bool AutoModel::_prefix_insert(PrefixSlotCache& cache, chat_meta_info_t& meta_info, std::vector<int>& tokens, const std::vector<int>& full_tokens,
                               const std::vector<uint64_t>& image_hashes, size_t match_len, const std::string& boundary_marker,
                               void* payload, int last_image_token_index, std::function<bool()> is_cancelled,
                               std::optional<int> requested_max_new_tokens) {
    // Validate full prompt capacity before prefilling any boundary head or mutating slots.
    this->_validate_prompt_capacity(meta_info, full_tokens.size(), 0, requested_max_new_tokens);
    bool success = true;
    const bool skip_end = std::exchange(cache.skip_end_once, false);
    uint64_t head_prefill_ns = 0;
    // Save up to two shared heads while prefilling, each where a user turn starts:
    //   - the end of system + tools (the first user turn), so a prompt that shares only that part
    //     (another conversation, a side request) can resume there;
    //   - the history before the last user turn, so prompts that share everything but their last
    //     message (few-shot examples, a document followed by different questions) can resume there.
    // A prompt with pictures still to read is not split.
    const PrefixSlotCache::heads_t heads = cache.plan_heads(
        full_tokens, PrefixSlotCache::find_user_turns(full_tokens, this->tokenizer->encode(boundary_marker)), match_len, payload == nullptr);
    auto save_head = [&](size_t length) {
        std::vector<int> head(full_tokens.begin(), full_tokens.begin() + length);
        chat_meta_info_t head_meta;
        head_meta.max_prefill_len = meta_info.max_prefill_len;
        if (!this->_shared_insert(head_meta, head, is_cancelled, nullptr, 0, std::nullopt, false)) {
            meta_info.stop_reason = head_meta.stop_reason;
            meta_info.error_message = head_meta.error_message;
            meta_info.error_code = head_meta.error_code;
            return false;
        }
        head_prefill_ns += head_meta.prefill_duration;
        const std::vector<int> head_tokens(full_tokens.begin(), full_tokens.begin() + length);
        cache.set_live(head_tokens);
        cache.save(head_tokens, image_hashes, true, 0); // keeps the hashes of the pictures inside the head
        return true;
    };
    if (heads.save_boundary) {
        success = save_head(heads.boundary);
    }
    if (success && heads.save_history) {
        success = save_head(heads.history);
    }
    if (success) {
        flm_prof::scope prof_insert("app.shared_insert");
        success = payload != nullptr
            ? this->_shared_insert(meta_info, tokens, is_cancelled, payload, last_image_token_index, requested_max_new_tokens)
            : this->_shared_insert(meta_info, tokens, is_cancelled, nullptr, 0, requested_max_new_tokens);
    }
    if (!success) {
        this->_prefix_cold_start(cache); // cancelled or failed half way: the engine holds part of a prompt; the slots are intact
        return false;
    }
    // the second pass only saw the tokens after the boundary slot as new
    meta_info.cached_prompt_tokens = static_cast<int>(match_len);
    meta_info.prefill_duration += head_prefill_ns;
    cache.set_live(full_tokens);
    cache.set_last_prompt(full_tokens);
    // the end of this prompt keeps only what follows the longest shared head a slot holds
    if (skip_end) {
        header_print("FLM", "Prefix cache: end snapshot not saved (a single-turn image request cannot be resumed)");
    } else if (!cache.boundary_only) {
        flm_prof::scope prof_save("app.cache_save");
        cache.save(full_tokens, image_hashes, false, cache.end_kv_from(full_tokens, heads));
    }
    meta_info.prefix_cache = cache.report();
    return true;
}

void AutoModel::_shared_validate_capacity(std::size_t rendered_tokens,
                                          std::optional<int> requested,
                                          std::size_t trim_tokens,
                                          std::size_t engine_lead) const {
    const std::size_t max_len = static_cast<std::size_t>(this->MAX_L);
    const std::size_t cap = static_cast<std::size_t>(this->decode_cap());
    if (max_len == 0 || cap == 0) return;
    const bool cap_uses_rendered =
        this->backend_ && this->backend_->id() == flm::backend::kOgaHipepBackendId;
    const bool has_backend_decode_cap =
        this->backend_ && this->backend_->max_decode_length() > 0;
    flm::route::ContextCapacityInput capacity_in;
    capacity_in.rendered_tokens = static_cast<long long>(rendered_tokens);
    capacity_in.trim_tokens = static_cast<long long>(trim_tokens);
    capacity_in.engine_lead = static_cast<long long>(engine_lead);
    capacity_in.max_length = static_cast<long long>(max_len);
    capacity_in.decode_cap = static_cast<long long>(cap);
    capacity_in.cap_uses_rendered_tokens = cap_uses_rendered;
    capacity_in.first_token_from_prefill = (!has_backend_decode_cap && engine_lead == 0);
    const long long offered = flm::route::offered_output_tokens(capacity_in);
    const std::size_t available_output = offered > 0 ? static_cast<std::size_t>(offered) : 0;
    const auto normalized = normalize_requested_max_new_tokens(requested);
    const flm::route::OutputBudget budget = flm::route::resolve_output_budget(
        static_cast<long long>(available_output),
        static_cast<long long>(this->backend_traits_.capabilities.max_output_tokens),
        normalized ? std::optional<long long>(*normalized) : std::nullopt);
    if (budget.effective_limit <= 0) {
        std::ostringstream message;
        message << "Request exceeds the " << cap
                << "-token limit of backend '" << this->backend_id()
                << "': rendered prompt has " << rendered_tokens << " tokens";
        if (normalized) message << " and requested output has " << *normalized << " tokens";
        message << " (available output capacity: " << available_output << " tokens)";
        throw ModelRequestError(400, false, message.str());
    }
}

prompt_reuse_t AutoModel::_plan_reuse(const std::vector<int>& tokens, const std::vector<prompt_media_t>& media) {
    prompt_reuse_t plan = plan_prompt_reuse(this->token_history, tokens, media,
                                            this->history_media_ ? &*this->history_media_ : nullptr);
    if (plan.reason == prompt_reuse_t::kInsideMedia || plan.reason == prompt_reuse_t::kMediaChanged) {
        // _shared_insert alone would keep the history: it does not see where the items are, nor what they hold
        header_print("FLM", (plan.reason == prompt_reuse_t::kInsideMedia
                                 ? "Prompt cache ends inside an image or audio clip, clearing context..."
                                 : "An image or audio clip in the cached part of the prompt changed, clearing context..."));
        clear_context();
    }
    // the other clears are _shared_insert's own, made when it gets there
    this->planned_skip_ = plan.skip;
    this->planned_media_ = media;
    const size_t dropped = std::accumulate(plan.skipped_media.begin(), plan.skipped_media.end(), size_t{0});
    if (dropped > 0) {
        header_print("FLM", "Prompt-cache hit: dropped " << plan.skipped_media[prompt_media_t::kImage] << " cached image(s) and "
                            << plan.skipped_media[prompt_media_t::kAudio] << " cached audio clip(s)"
                            << (plan.skipped_media[prompt_media_t::kVideo]
                                    ? " and " + std::to_string(plan.skipped_media[prompt_media_t::kVideo]) + " cached video(s)"
                                    : std::string())
                            << " from payload");
    }
    return plan;
}

std::vector<int> AutoModel::_encode_prompt(const chat_meta_info_t& meta, const lm_uniform_input_t& input,
                                           const std::string& rendered) {
    if (!meta.text_completion) return tokenizer->encode(rendered);

    auto tokens = encode_text(input.prompt);
    if (tokens.empty()) {
        throw ModelRequestError(400, false, "Text Completions prompt must encode to at least one token");
    }

    const auto contains_token = [&](int id) {
        return id >= 0 && std::find(tokens.begin(), tokens.end(), id) != tokens.end();
    };
    bool media = contains_token(prefix_cache_.image_token_id);
    if (tokenizer) {
        for (const char* marker : {"<|image_pad|>", "<|video_pad|>", "<|audio_pad|>",
                                   "<image_soft_token>", "<audio_soft_token>", "<|image|>", "<|audio|>",
                                   "<start_of_image>", "<start_of_audio>", "<|video|>"}) {
            media = media || contains_token(tokenizer->token_to_id(marker));
        }
    }
    if (media) {
        throw ModelRequestError(400, false, "Text Completions cannot include media placeholders");
    }

    if (add_completion_bos_ && bos_token_id >= 0 && tokens.front() != bos_token_id) {
        tokens.insert(tokens.begin(), bos_token_id);
    }
    _shared_validate_capacity(tokens.size(), input.requested_max_new_tokens);
    return tokens;
}

bool AutoModel::_shared_insert(chat_meta_info_t& meta_info, std::vector<int>& tokens, std::function<bool()> is_cancelled, void* payload, int first_len_run, std::optional<int> requested_max_new_tokens, bool sample_next) {
    // taken first, so a request that throws below cannot leave it for the next one; a prefill-only head pass
    // (_prefix_insert) leaves the plan to the pass that reads the rest of the prompt
    const std::optional<size_t> planned_skip = sample_next ? std::exchange(this->planned_skip_, std::nullopt) : std::nullopt;
    std::optional<std::vector<prompt_media_t>> planned_media;
    if (sample_next) planned_media = std::exchange(this->planned_media_, std::nullopt);
    const bool forget_prefix_slots = sample_next ? std::exchange(this->pending_prefix_forget_, false) : false;
    if (sample_next) {
        this->_validate_prompt_capacity(meta_info, tokens.size(), 0, requested_max_new_tokens);
    } else {
        this->_shared_validate_capacity(tokens.size(), std::nullopt, 0, 0);
    }

    if (forget_prefix_slots && this->prefix_cache_.enabled()) {
        this->prefix_cache_.forget_all();
    }
    // Server-side prompt-cache miss clear is deferred until capacity validation passes,
    // so a rejected HTTP 400 request never destroys the resident conversation's KV cache.
    if (sample_next && meta_info.clear_context_on_miss) {
        meta_info.clear_context_on_miss = false;
        this->clear_context();
    }

    // a prefill-only pass (sample_next false) is the head of a longer prompt: the
    // turn, its constraint and the sampler's penalty history all belong to the
    // pass that finishes the prompt
    if (sample_next) {
        this->_begin_turn(meta_info, tokens);
    }

    // print token history
    // header_print("DEBUG", "Current token history: ");
    // for (size_t i = 0; i < this->token_history.size(); i++) {
    //     std::cout << this->token_history[i] << " ";
    // }
    // std::cout << std::endl;
    // // print tokens to insert
    // header_print("DEBUG", "Tokens to insert: ");
    // for (size_t i = 0; i < tokens.size(); i++) {
    //     std::cout << tokens[i] <<  " ";
    // }
    // std::cout << std::endl;

    // skip the part of the prompt the engine already holds; the rule is plan_prompt_reuse's, which the
    // models with media asked already (_plan_reuse) to trim their payload the same way
    const prompt_reuse_t plan = plan_prompt_reuse(this->token_history, tokens);
    if (plan.clear) {
        if (is_server_mode && plan.reason == prompt_reuse_t::kDiverged) {
            header_print("FLM", "Conversation context diverged from cache, clearing context...");
        }
        // kWholePrompt: the engine holds the whole prompt already (the same request again), but
        // sampling needs the logits of its last token, and the cache cannot step back one
        clear_context();
    }
    const size_t skip_count = plan.skip;
    if (payload != nullptr && planned_skip && *planned_skip != skip_count) {
        // the payload was trimmed for another skip: its items would land on the wrong rows
        clear_context();
        throw std::logic_error("prompt cache: the payload was trimmed for a skip of " + std::to_string(*planned_skip) +
                               " tokens, but the engine keeps " + std::to_string(skip_count));
    }
    tokens.erase(tokens.begin(), tokens.begin() + skip_count);

    if (this->total_tokens + tokens.size() >= this->MAX_L){
        header_print("WARNING", "Max length reached, stopping prefilling...");
        meta_info.error_message = "Prompt does not fit in the context window: " + std::to_string(tokens.size()) +
                                  " new prompt tokens on top of the " + std::to_string(this->total_tokens) +
                                  " already held exceed the context length of " + std::to_string(this->MAX_L) + " tokens";
        meta_info.error_code = 400;
        return false;
    }
    for (int token : tokens){
        this->token_history.push_back(token);
    }
    if (planned_media) {
        this->history_media_ = std::move(*planned_media);
    } else if (skip_count == 0) {
        this->history_media_ = std::vector<prompt_media_t>{};   // a prompt read in without a plan has no known media
    }
    buffer<bf16> y;

    const std::uint64_t replayed_before = this->backend_ ? this->backend_->replayed_tokens() : 0;
    const std::uint64_t reused_before = this->backend_ ? this->backend_->reused_tokens() : 0;
    auto prefill_start_time = this->profiler_list[PREFILL_TIME].start();

    y = _chunked_insert(meta_info, tokens, is_cancelled, payload, first_len_run);

    auto prefill_end_time = this->profiler_list[PREFILL_TIME].stop(tokens.size());
    flm_prof::emit("app.engine_prefill", (double)time_utils::duration_ns(prefill_start_time, prefill_end_time).first / 1e6,
                   "tokens=" + std::to_string(tokens.size()) + " skip=" + std::to_string(skip_count));
    meta_info.prefill_duration = (uint64_t)time_utils::duration_ns(prefill_start_time, prefill_end_time).first;
    // `tokens` was trimmed to the uncached suffix above, so add the prefix served
    // from the KV cache back on: usage.prompt_tokens is the whole prompt, and the
    // cached part is reported separately rather than subtracted. What the engine
    // had to run again of that prefix did not come from its cache; what it found
    // already run of the rest (another conversation's state) did.
    const std::uint64_t replayed = this->backend_ ? this->backend_->replayed_tokens() - replayed_before : 0;
    const std::uint64_t reused = this->backend_ ? this->backend_->reused_tokens() - reused_before : 0;
    meta_info.cached_prompt_tokens = static_cast<int>(skip_count - std::min<std::uint64_t>(skip_count, replayed) +
                                                      std::min<std::uint64_t>(reused, tokens.size()));
    meta_info.prompt_tokens = static_cast<int>(skip_count + tokens.size());

    if (meta_info.stop_reason == CANCEL_DETECTED || meta_info.stop_reason == ERROR_DETECTED) {
        return false;
    }

    this->total_tokens += tokens.size();
    if (this->total_tokens >= this->MAX_L){
        header_print("WARNING", "Max length reached, stopping prefilling...");
    }
    if (!sample_next) {
        return true;
    }
    this->profiler_list[SAMPLING_TIME].start();
    const auto prof_sample_start = flm_prof::now();
    this->last_token = this->_sample(y, meta_info);
    flm_prof::since("app.prefill_sample", prof_sample_start);
    meta_info.insert_sample_pending = true;
    this->profiler_list[SAMPLING_TIME].stop(1);
    return true;
}

buffer<bf16> AutoModel::_chunked_insert(chat_meta_info_t& meta_info, std::vector<int>& tokens, std::function<bool()> is_cancelled, void* payload, int first_len_run) {
    int max_prefill_len = meta_info.max_prefill_len;
    // log2 of a non-positive length is not a number to shift by; an unset or
    // degenerate limit means "no chunking", which the < 512 branch below is
    if (max_prefill_len > 0) {
        // make max_prefill_len a 2^n
        max_prefill_len = 1 << static_cast<int>(std::ceil(std::log2(max_prefill_len)));
    }
    buffer<bf16> y;
    // test hook, off unless set: FLM_TEST_PREFILL_FAULT=throw|false makes a prefill whose prompt contains the text
    // FLM_TEST_PREFILL_FAULT throw / be refused (ERROR_DETECTED), as a failing engine would (src/test/openai_api_test)
    static const std::string prefill_fault = [] {
        const char* v = std::getenv("FLM_TEST_PREFILL_FAULT");
        return std::string(v != nullptr ? v : "");
    }();
    // An extension frontend owns its tokenizer, so the host has none to decode with.
    if (!prefill_fault.empty() && this->tokenizer && this->tokenizer->decode(tokens).find("FLM_TEST_PREFILL_FAULT") != std::string::npos) {
        if (prefill_fault == "throw") {
            throw std::runtime_error("FLM_TEST_PREFILL_FAULT: injected prefill failure");
        }
        if (prefill_fault == "false") {
            meta_info.stop_reason = ERROR_DETECTED;
            meta_info.error_message = "FLM_TEST_PREFILL_FAULT: injected prefill refusal";
            meta_info.error_code = 500;
            return y;
        }
    }
    if (max_prefill_len < 512) {
        if (is_cancelled()) {
            meta_info.stop_reason = CANCEL_DETECTED;
            return y;
        }
        y = this->lm_engine->prefill(tokens, payload);
    }
    else{
        if (first_len_run > 0) {
            int new_max_len = 1 << static_cast<int>(std::ceil(std::log2(first_len_run)));
            if (new_max_len > max_prefill_len) {
                max_prefill_len = new_max_len;
            }
        }
        // A payload's tokens have to stay in the first chunk, which the
        // first_len_run widening above sized for them.
        const bool aligned = payload == nullptr && this->backend_ &&
                             this->backend_->aligns_prefill_chunks();
        const int lead = aligned
            ? this->lm_engine->get_current_context_length() % max_prefill_len
            : 0;
        int chunks = (lead + static_cast<int>(tokens.size()) + max_prefill_len - 1) / max_prefill_len;
        if (chunks > 1 && this->backend_) {
            this->backend_->expect_prefill(tokens);
        }
        for (int i = 0; i < chunks; i++) {
            int start = std::max(0, i * max_prefill_len - lead);
            int end = std::min(static_cast<int>(tokens.size()), (i + 1) * max_prefill_len - lead);
            std::vector<int> chunk_tokens(tokens.begin() + start, tokens.begin() + end);
            header_print("FLM", "Prefill chunk " + std::to_string(i+1) + "/" + std::to_string(chunks) + " with " + std::to_string(chunk_tokens.size()) + " tokens");
            if (is_cancelled()) {
                meta_info.stop_reason = CANCEL_DETECTED;
                break;
            }
            if (i + 1 < chunks && this->backend_) {
                this->backend_->skip_next_logits();
            }
            buffer<bf16> chunk_y = this->lm_engine->prefill(chunk_tokens, (i == 0)? payload : nullptr);
            if (i == chunks - 1) {
                // Moved, not copied: buffer's copy is shallow and does not take
                // ownership, so a copy of logits the engine owns (the core
                // engines return them that way) dangles once chunk_y goes.
                y = std::move(chunk_y);
            }
        }
    }
    return y;
}

const flm::chat::message_role_support& AutoModel::message_roles() {
    static const std::string no_template;
    const std::string& source = this->chat_tmpl ? this->chat_tmpl->source() : no_template;
    if (!this->message_roles_probed_ || source != this->message_roles_source_) {
        // through the model's own apply_chat_template: the same extra context and render options as a request
        this->message_roles_ = flm::chat::probe_message_roles([this](const nlohmann::ordered_json& messages) {
            nlohmann::ordered_json copy = messages;
            return this->apply_chat_template(copy);
        });
        this->message_roles_source_ = source;
        this->message_roles_probed_ = true;
        if (this->is_server_mode) {
            header_print("FLM", std::string("Chat template roles: developer ") +
                                (this->message_roles_.renders_developer ? "rendered" : "sent as system") +
                                ", later system " +
                                (this->message_roles_.accepts_later_system ? "rendered in place" : "sent as a <system-reminder> user turn") +
                                ", consecutive user " +
                                (this->message_roles_.accepts_consecutive_user ? "rendered as separate turns" : "merged"));
        }
    }
    return this->message_roles_;
}

std::string AutoModel::_render_chat_template(minja::chat_template_inputs& inputs, bool continue_final_message,
                                             const minja::chat_template_options& options,
                                             void (*prepare_messages)(nlohmann::ordered_json&)) {
    const auto template_label = [&]() -> std::string {
        return this->current_model.empty() ? "chat template" : this->current_model + " chat template";
    };
    if (!continue_final_message) {
        inputs.add_generation_prompt = true;
        if (prepare_messages) prepare_messages(inputs.messages);
        try {
            return this->chat_tmpl->apply(inputs, options);
        } catch (const minja::TemplateException& e) {
            throw ModelRequestError(400, false, template_label() + ": " + e.what(), "invalid_request_error");
        }
    }
    if (inputs.messages.empty() || inputs.messages.back().value("role", "") != "assistant") {
        throw ModelRequestError(400, false, "continue_final_message requires the last message to have role \"assistant\"",
                                "invalid_request_error");
    }
    const auto render = [&](const nlohmann::ordered_json& messages, bool add_generation_prompt) {
        minja::chat_template_inputs chat = inputs;
        chat.messages = messages;
        if (prepare_messages) prepare_messages(chat.messages);
        chat.add_generation_prompt = add_generation_prompt;
        return this->chat_tmpl->apply(chat, options);
    };
    try {
        chat_continued continued = chat_continue_prompt(render, inputs.messages);
        // the output parser looks for an open reasoning block in this turn only, not in what the user wrote earlier
        this->continued_turn_ = std::move(continued.turn);
        return continued.prompt;
    } catch (const minja::TemplateException& e) {
        throw ModelRequestError(400, false, template_label() + ": " + e.what(), "invalid_request_error");
    } catch (const std::invalid_argument& e) {
        throw ModelRequestError(400, false, e.what(), "invalid_request_error");
    }
}

void AutoModel::_begin_turn(chat_meta_info_t& meta_info, const std::vector<int>& prompt_tokens) {
    // keep the end of the prompt as the model sees it: generation continues from
    // there, so it tells the output parser whether a reasoning block is already open.
    // A continued message may have opened one anywhere in its text, so then it is
    // the whole continued turn.
    constexpr size_t PROMPT_TAIL_TOKENS = 32;
    meta_info.prompt_tail.clear();
    if (meta_info.continue_final_message) {
        meta_info.prompt_tail = this->continued_turn_;
    }
    else {
        for (size_t i = prompt_tokens.size() > PROMPT_TAIL_TOKENS ? prompt_tokens.size() - PROMPT_TAIL_TOKENS : 0;
             i < prompt_tokens.size(); i++) {
            meta_info.prompt_tail += this->token_text(prompt_tokens[i]);
        }
    }
    // thinking off: the template closed an empty block where the turn starts. A model
    // that opens another one anyway (LFM3 does) would answer inside it, so the sampler
    // keeps the opener out (_sample_masked). A continued message, and a Text Completions
    // prompt, are the client's text: nothing is banned there.
    meta_info.reasoning_closed = !meta_info.preserve_prompt_tokens() &&
                                 chat_format_reasoning_closed(this->chat_format, meta_info.prompt_tail);
    if (meta_info.constraint) {
        // a grammar that lets a continued message stop inside a call is a tool grammar,
        // so it starts inside that call; a token ban ignores the prefill
        meta_info.constraint->start(chat_format_prefill(this->chat_format, meta_info.prompt_tail,
                                                        meta_info.continue_final_message, true));
    }
}

std::string AutoModel::token_text(int token) {
    try {
        return this->tokenizer->run_time_decoder(token);
    } catch (const std::runtime_error&) {
        // added tokens outside the byte map, e.g. DeepSeek's <｜Assistant｜>,
        // are stored as plain text; the full decoder handles them
        return this->tokenizer->decode({token});
    }
}

std::vector<int> AutoModel::encode_text(const std::string& text) {
    return tokenizer->encode(text);
}

int AutoModel::reasoning_open_id() {
    const std::string& open = this->chat_format.reasoning_start;
    if (!this->reasoning_open_known_ || this->reasoning_open_for_ != open) {
        this->reasoning_open_id_ = -1;
        if (!open.empty() && this->tokenizer) {
            std::vector<int> ids = this->encode_text(open);
            if (this->has_bos_token && !ids.empty() && ids.front() == this->bos_token_id) {
                ids.erase(ids.begin());
            }
            // a marker spelled over several tokens cannot be taken out by one id; it is left alone
            if (ids.size() == 1) this->reasoning_open_id_ = ids.front();
        }
        this->reasoning_open_for_ = open;
        this->reasoning_open_known_ = true;
    }
    return this->reasoning_open_id_;
}

std::string AutoModel::tokenizer_json_path() const {
    return (std::filesystem::path(model_path) / "tokenizer.json").string();
}

template <typename At, typename Draw>
int AutoModel::_sample_masked(std::size_t n, At at, Draw draw, chat_meta_info_t& meta_info, bool no_eos,
                              sample_logprobs_t* raw) {
    decode_constraint* constraint = meta_info.constraint.get();
    bool masked = constraint != nullptr && constraint->fill_mask(this->constraint_mask_);
    // ignore_eos / min_tokens: take the EOS ids out of the allowed set
    if (no_eos) {
        const size_t words = (n + 31) / 32;
        if (!masked) {
            this->constraint_mask_.assign(words, 0xFFFFFFFFu);
        } else if (this->constraint_mask_.size() < words) {
            this->constraint_mask_.resize(words, 0u);
        }
        // only a grammar's mask needs restoring below: without one the mask goes unused
        std::vector<uint32_t> saved;
        if (masked) saved = this->constraint_mask_;
        for (int id : this->eos_token_ids) {
            if (id >= 0 && static_cast<size_t>(id) < n) {
                this->constraint_mask_[id / 32] &= ~(1u << (id % 32));
            }
        }
        // A grammar that only allows EOS has nothing left once EOS is masked.
        // min_tokens still keeps that EOS. ignore_eos must not: a fixed-length
        // replay asks for a fixed completion length even when tools are bound,
        // so drop the grammar and sample any non-EOS token until max_tokens.
        bool any = false;
        for (uint32_t w : this->constraint_mask_) { if (w) { any = true; break; } }
        if (any) {
            masked = true;
        } else if (meta_info.ignore_eos) {
            this->constraint_mask_.assign(words, 0xFFFFFFFFu);
            for (int id : this->eos_token_ids) {
                if (id >= 0 && static_cast<size_t>(id) < n) {
                    this->constraint_mask_[id / 32] &= ~(1u << (id % 32));
                }
            }
            masked = true;
            meta_info.constraint.reset();
            constraint = nullptr;
        } else if (masked) {
            this->constraint_mask_ = saved;
        }
    }
    // thinking off (meta_info.reasoning_closed): no new reasoning block either, even
    // where no grammar runs. One bit out of the vocabulary; a grammar's own mask with
    // reasoning off has it cleared already.
    if (meta_info.reasoning_closed) {
        const int open = this->reasoning_open_id();
        if (open >= 0 && static_cast<size_t>(open) < n) {
            const size_t words = (n + 31) / 32;
            if (!masked) {
                this->constraint_mask_.assign(words, 0xFFFFFFFFu);
            } else if (this->constraint_mask_.size() < words) {
                this->constraint_mask_.resize(words, 0u);
            }
            this->constraint_mask_[open / 32] &= ~(1u << (open % 32));
            masked = true;
        }
    }
    // The mask goes to the sampler, which applies it to its own copy: the logits
    // live in the engine's device-mapped buffer and are never written here.
    // Inside a tool call or a response_format body the grammar dictates the text,
    // so the repetition penalties stay off there.
    this->sampler->penalties_paused = constraint != nullptr && constraint->penalty_free();
    int token = draw(masked ? &this->constraint_mask_ : nullptr, raw);
    this->sampler->penalties_paused = false;
    auto allowed = [this](size_t i) {
        return i / 32 < this->constraint_mask_.size() && ((this->constraint_mask_[i / 32] >> (i % 32)) & 1u);
    };
    if (masked && (token < 0 || !allowed(static_cast<size_t>(token)))) {
        // Only happens when the logits themselves are broken (NaN everywhere
        // makes the argmax land on 0): stay inside the grammar regardless.
        int first = -1;
        int best = -1;
        float best_logit = -std::numeric_limits<float>::infinity();
        for (size_t i = 0; i < n; i++) {
            if (!allowed(i)) {
                continue;
            }
            const float v = at(i);
            if (first < 0) first = static_cast<int>(i);
            if (v > best_logit) {  // NaN never compares greater
                best = static_cast<int>(i);
                best_logit = v;
            }
        }
        if (first < 0) {
            // nothing allowed at all: keep the sample, the constraint gives itself up on it
            header_print("WARNING", "The decoding constraint allows no token here, keeping sampled token " << token);
        } else {
            header_print("WARNING", "Sampled token " << token << " is outside the decoding constraint, using "
                         << (best >= 0 ? best : first) << " instead");
            token = best >= 0 ? best : first;
        }
    }
    if (constraint != nullptr) {
        constraint->accept(token);
    }
    return token;
}

bool AutoModel::_eos_masked(const chat_meta_info_t& meta_info, int ahead) const {
    return meta_info.ignore_eos || meta_info.generated_tokens + ahead < meta_info.min_tokens;
}

int AutoModel::_sample(buffer<bf16>& logits, chat_meta_info_t& meta_info, int ahead) {
    if (!this->sampler ||
        logits.size() < static_cast<std::size_t>(this->sampler->in_features)) {
        throw std::runtime_error(
            "Backend returned fewer logits than the frontend vocabulary");
    }
    sample_logprobs_t raw;
    raw.top_n = meta_info.logprobs_top_n;
    const int token = this->_sample_masked(
        logits.size(),
        [&logits](size_t i) { return static_cast<float>(logits[i]); },
        [this, &logits](const std::vector<uint32_t>* mask, sample_logprobs_t* lp) {
            return this->sampler->sample(logits, mask, lp);
        },
        meta_info, this->_eos_masked(meta_info, ahead),
        meta_info.logprobs_top_n >= 0 ? &raw : nullptr);
    // The chosen token's logprob is read here rather than in the sampler: the
    // fallback in _sample_masked() may have replaced what the sampler picked.
    meta_info.last_sample_logged = meta_info.logprobs_top_n >= 0 &&
        this->_record_logprob(meta_info, token, static_cast<float>(logits[token]), raw);
    meta_info.insert_sample_pending = false;
    return token;
}

std::vector<int> AutoModel::_sample_draft(const bf16* rows, int vocab, const int* drafts, int n_drafts,
                                         chat_meta_info_t& meta_info) {
    std::vector<int> emitted;
    emitted.reserve(n_drafts + 1);
    for (int i = 0; i <= n_drafts; i++) {
        buffer<bf16> row(const_cast<bf16*>(rows) + static_cast<size_t>(i) * vocab, static_cast<size_t>(vocab));
        const int token = this->_sample(row, meta_info, i);
        emitted.push_back(token);
        if (this->is_eos(token) || i == n_drafts || token != drafts[i]) break;
    }
    return emitted;
}

int AutoModel::_sample_row(const float* row, int vocab, chat_meta_info_t& meta_info, int ahead, bool greedy) {
    if (!this->sampler || (!greedy && vocab < this->sampler->in_features)) {
        throw std::runtime_error(
            "Backend returned fewer logits than the frontend vocabulary");
    }
    return this->_sample_masked(
        static_cast<std::size_t>(vocab),
        [row](size_t i) { return row[i]; },
        [this, row, vocab, greedy](const std::vector<uint32_t>* mask, sample_logprobs_t*) {
            if (!greedy) return this->sampler->sample(row, mask, nullptr);
            int token = Sampler::argmax(row, vocab, mask);
            // nothing allowed, or NaN logits: the plain argmax (0 if every logit is NaN), which the fallback
            // replaces with an allowed token if there is one
            if (token < 0 && mask != nullptr) token = Sampler::argmax(row, vocab);
            return token < 0 ? 0 : token;
        },
        meta_info, this->_eos_masked(meta_info, ahead), nullptr);
}

bool AutoModel::_record_logprob(chat_meta_info_t& meta_info, int token, float token_logit,
                                sample_logprobs_t& raw) {
    // Special tokens never reach the output, so they have no place in its logprobs.
    if (!this->is_normal_token(token)) {
        return false;
    }
    meta_info.logprobs.push_back(chat_token_logprob{token, token_logit - raw.log_norm, std::move(raw.top)});
    return true;
}

void AutoModel::_force_token(chat_meta_info_t& meta_info, int token) {
    this->_skip_insert_sample(meta_info);
    if (meta_info.constraint) {
        meta_info.constraint->accept_forced(token);
    }
}

void AutoModel::_skip_insert_sample(chat_meta_info_t& meta_info) {
    if (meta_info.insert_sample_pending) {
        if (meta_info.constraint) {
            meta_info.constraint->rollback(1);
        }
        // the sample never reaches the output, so neither does its logprob
        if (meta_info.last_sample_logged) {
            meta_info.logprobs.pop_back();
            meta_info.last_sample_logged = false;
        }
    }
    meta_info.insert_sample_pending = false;
}

std::shared_ptr<decode_constraint> AutoModel::make_constraint(const chat_constraint_request& request) {
    chat_vocab vocab;
    vocab.size = static_cast<size_t>(this->sampler->in_features);
    vocab.encode = [this](const std::string& text) {
        std::vector<int> ids = this->encode_text(text);
        if (this->has_bos_token && !ids.empty() && ids.front() == this->bos_token_id) {
            ids.erase(ids.begin());
        }
        return ids;
    };
    vocab.stop_tokens = this->eos_token_ids;
    vocab.tokenizer_json = this->tokenizer_json_path();

    auto engine = [this, &vocab]() -> chat_grammar_engine& {
        if (!this->grammar_engine_ || this->grammar_engine_path_ != vocab.tokenizer_json) {
            auto start = time_utils::now();
            this->grammar_engine_ = std::make_unique<chat_grammar_engine>(vocab, this->chat_format);
            this->grammar_engine_path_ = vocab.tokenizer_json;
            header_print("FLM", "Grammar engine ready in "
                         << time_utils::duration_ns(start, time_utils::now()).first / 1000000 << " ms");
        }
        return *this->grammar_engine_;
    };
    // thinking turned off on the model, not just in the request: the grammar must
    // not offer a reasoning block either, or a model kept from its first choice of
    // token (Gemma4 before a JSON answer) escapes into one
    chat_constraint_request effective = request;
    if (!this->thinking_enabled()) {
        effective.allow_reasoning = false;
    }
    // a model never shown the tools would make up the arguments of a call it is forced into
    if (!this->tools_enabled()) {
        if (request.tool_choice == chat_tool_choice::REQUIRED || request.tool_choice == chat_tool_choice::FUNCTION) {
            throw std::invalid_argument("this model does not support tool calling; tool_choice must be \"auto\" or \"none\"");
        }
        effective.tools = nullptr;
    }
    return chat_make_constraint(this->chat_format, effective, vocab, engine);
}

std::string AutoModel::_shared_generate(chat_meta_info_t& meta_info, int length_limit, std::ostream& os, std::function<bool()> is_cancelled) {
    return this->_shared_generate(meta_info, length_limit, os, std::move(is_cancelled), {});
}

std::string AutoModel::_shared_generate(chat_meta_info_t& meta_info, int length_limit, std::ostream& os,
                                       std::function<bool()> is_cancelled,
                                       const std::function<std::vector<int>(int, int)>& decode_batch) {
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
    int last_sampled_token = this->last_token;
    this->token_history.push_back(this->last_token);
    // the sample insert() took is the reply's first token, and counts toward the limit
    meta_info.generated_tokens++;
    if (this->is_normal_token(last_sampled_token) && last_sampled_token != -1){
        std::string token_str = this->token_text(last_sampled_token);
        result += token_str;
        os << token_str << std::flush;

    }
    if (this->is_eos(last_sampled_token) && !meta_info.ignore_eos){
        // Sampled from the prefill, so no engine has run it.
        this->token_history.pop_back();
        meta_info.stop_reason = reason;
        return result;
    }
    this->profiler_list[DECODING_TIME].reset();
    this->profiler_list[TKOEN_DECODE_TIME].reset();
    // Some backends refuse to decode past a limit of their own, below MAX_L.
    const uint32_t decode_cap = this->decode_cap();
    const uint32_t backend_out_cap = this->backend_traits_.capabilities.max_output_tokens;
    if (backend_out_cap > 0 && (length_limit <= 0 || static_cast<uint32_t>(length_limit) > backend_out_cap)) {
        length_limit = static_cast<int>(std::min<uint32_t>(
            backend_out_cap, static_cast<uint32_t>(std::numeric_limits<int>::max())));
    }
    std::vector<int> batch;
    size_t next = 0;
    if (this->total_tokens >= decode_cap){
        header_print("WARNING", "Max length reached, stopping generation...");
        reason = MAX_LENGTH_REACHED;
    }
    else if ((length_limit > 0) && (meta_info.generated_tokens >= length_limit)){
        reason = MAX_LENGTH_REACHED;
    }
    else while (true){
        // Running out of window is a truncation, not the model choosing to
        // stop, and the caller has to be able to tell those apart: this is
        // what becomes `done_reason` over the API. Testing the cap here rather
        // than in the loop condition is what records it.
        if (this->total_tokens >= decode_cap){
            reason = MAX_LENGTH_REACHED;
            break;
        }
        // Drain the samples whose inputs the engine already committed before honoring cancellation.
        if (next == batch.size() && is_cancelled()) {
            reason = CANCEL_DETECTED;
            break;
        }
        if (decode_batch && next == batch.size()) {
            int budget = static_cast<int>(decode_cap - this->total_tokens);
            if (length_limit > 0) budget = std::min(budget, length_limit - meta_info.generated_tokens);
            const auto sampling_before = this->profiler_list[SAMPLING_TIME].get_total_time();
            this->profiler_list[DECODING_TIME].start();
            batch = decode_batch(last_sampled_token, budget);
            if (!batch.empty()) {
                this->profiler_list[DECODING_TIME].stop(batch.size());
                const auto sampling_after = this->profiler_list[SAMPLING_TIME].get_total_time();
                const double sampling_delta_us =
                    time_utils::cast_to_us(sampling_after).first - time_utils::cast_to_us(sampling_before).first;
                if (sampling_delta_us > 0.0) {
                    this->profiler_list[DECODING_TIME].add_time(-static_cast<int64_t>(sampling_delta_us));
                }
                if (const uint64_t prime_us = this->lm_engine->last_speculation_prime_us()) {
                    this->profiler_list[DECODING_TIME].add_time(-static_cast<int64_t>(prime_us));
                    this->profiler_list[PREFILL_TIME].add_time(static_cast<int64_t>(prime_us));
                }
            }
            next = 0;
        }
        int sampled_token;
        if (next < batch.size()) {
            sampled_token = batch[next++];
        } else {
            this->profiler_list[DECODING_TIME].start();
            buffer<bf16> y = this->lm_engine->forward(last_sampled_token);
            this->profiler_list[DECODING_TIME].stop(1);

            this->profiler_list[SAMPLING_TIME].start();
            sampled_token = this->_sample(y, meta_info);
            this->profiler_list[SAMPLING_TIME].stop(1);
        }
        this->total_tokens++;
        last_sampled_token = sampled_token;

        this->profiler_list[TKOEN_DECODE_TIME].start();
        if (this->is_normal_token(sampled_token)){ // filter out special tokens
            std::string token_str = this->token_text(sampled_token);
            os << token_str << std::flush;
            result += token_str;
        }
        this->profiler_list[TKOEN_DECODE_TIME].stop(1);
        this->token_history.push_back(sampled_token);
        if (this->is_eos(sampled_token) && !meta_info.ignore_eos){
            meta_info.generated_tokens++;
            // The FastFlowLM engines want one more forward() to keep their KV
            // cache in step. Two things can say no: a frontend whose cache is
            // discarded anyway (forward_on_eos), and a backend that caps its
            // own decode and would reject the call.
            // The forward writes row total_tokens, which is past the end of the
            // engine's KV window once the context is full.
            if (this->forward_on_eos && this->total_tokens < decode_cap &&
                (!this->backend_ || this->backend_->forwards_past_eos())) {
                this->lm_engine->forward(last_sampled_token);
                // Counted like any other row: a model whose insert() prefix-matches
                // the next prompt without a restore keeps total_tokens across turns,
                // and every MAX_L check would otherwise fall one row short per turn.
                this->total_tokens++;
            } else {
                // The engine never ran it, so the next prompt has to carry it.
                this->token_history.pop_back();
            }
            break;
        }
        meta_info.generated_tokens++;
        if ((length_limit > 0) && (meta_info.generated_tokens >= length_limit)){
            reason = MAX_LENGTH_REACHED;
            break;
        }
        if (next == batch.size() && this->_stop_generation(meta_info)){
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
    // an eos run on the last row fills the window too, but nothing was stopped
    if (reason == MAX_LENGTH_REACHED && this->total_tokens >= decode_cap){
        header_print("WARNING", "Max length reached, stopping generation...");
    }
    if (this->log_raw_output) {
        std::cout << std::endl;
        this->print_raw_output(result);
    }
    return result;
}

void AutoModel::print_raw_output(const std::string& result) const {
    if (!this->log_raw_output) return;
    header_print("FLM", "Model RAW Output: \n" + result);
}

/// \brief Clear the context
/// \note The function will clear the context
/// \note The function will reset the total tokens
/// \note The function will reset the last token
/// \note The function will clear the context
/// \note The function will reset the total tokens
void AutoModel::clear_context() {
    this->prefix_cache_.clear_live(true); // the saved snapshots belong to other conversations too: keep them
    this->_clear_live_context();
}

bool AutoModel::_restore_checkpoint() {
    const int restore_idx = this->lm_engine->restore();
    if (restore_idx >= 0 && static_cast<size_t>(restore_idx) == this->checkpoint_his.size()) {
        this->total_tokens = static_cast<uint32_t>(restore_idx);
        this->_restore_history();
        return true;
    }
    // Restore failed (< 0, no valid checkpoint) or rewound to a length that does not
    // match checkpoint_his. Never assign a negative index to uint32_t total_tokens
    // (which wraps to UINT32_MAX and triggers a bogus "Max length reached" error).
    // Clear live state if the engine was mutated to a mismatched length or if
    // total_tokens is out of sync with token_history.
    if (restore_idx >= 0 || this->total_tokens != this->token_history.size()) {
        this->_clear_live_context();
    }
    return false;
}

void AutoModel::_clear_live_context() {
    this->total_tokens = 0;
    this->last_token = -1;
    this->token_history.clear();
    this->checkpoint_his.clear();
    this->_forget_history_media();
    // A poisoned engine would throw; drop the conversation and leave it alone
    // so the caller can still reload.
    if (this->backend_ && this->backend_->poisoned()) {
        if (this->sampler) this->sampler->reset_penalties();
        return;
    }
    this->lm_engine->clear_context();
    this->total_tokens = 0;
    this->sampler->reset_penalties();
    for (size_t i = 0; i < PROFILER_TYPE_NUM; i++) {
        this->profiler_list[i].reset();
    }
    this->last_prefill_time = { 0, "us" };
}


/// \brief Get the current context length
/// \note The function will get the current context length
/// \note The function will return the current context length
int AutoModel::get_current_context_length() {
    return this->total_tokens;
}

/// \brief Set the sampler
/// \param sampler_config the sampler config
/// \note The function will set the sampler
/// \note The function will reset the sampler
/// \note The function will set the sampler config
void AutoModel::set_sampler(sampler_config& sampler_config) {
    if (this->sampler != nullptr) {
        this->sampler.reset();
    }
    this->sampler = std::make_unique<Sampler>(this->lm_config->get("vocab_size"), sampler_config);
    this->loaded_sampler_config = sampler_config;
}

/// \brief Remember the settings a request may change, as the model loaded them
/// \note Call after load_model()
void AutoModel::save_request_settings() {
    this->loaded_thinking = this->thinking_enabled();
    this->save_model_request_settings();
}

/// \brief Put back the settings save_request_settings() remembered: sampling and thinking
/// \note Recreates the sampler, so its penalty window starts empty and, without a seed, its
///       random generator is seeded from the clock
void AutoModel::restore_request_settings() {
    this->seeded_request_ = false;
    sampler_config config = this->loaded_sampler_config;
    this->set_sampler(config);
    this->configure_parameter("enable_think", this->loaded_thinking);
    this->restore_model_request_settings();
}

/// \brief Set the max length
/// \param MAX_L the max length
/// \note The function will set the max length
/// \note The function will update the max length
void AutoModel::set_max_length(unsigned int MAX_L) {
    if (MAX_L < 1) {
        throw std::out_of_range(
            "Requested context length " + std::to_string(MAX_L) +
            " must be >= 1");
    }
    if (this->effective_context_limit_ != 0 && MAX_L > this->effective_context_limit_) {
        throw std::out_of_range(
            "Requested context length " + std::to_string(MAX_L) +
            " exceeds maximum supported context length " +
            std::to_string(this->effective_context_limit_));
    }
    this->MAX_L = std::max(MAX_L, this->MAX_L);
    if (this->lm_engine != nullptr) {
        this->lm_engine->update_max_length(MAX_L);
    }
}

/// \brief Show the model info
/// \note The function will show the model info
/// \note The function will return the model info
std::string AutoModel::show_model_info() {
    try {
        std::string ss = this->lm_config->_str();
        return ss;
    }
    catch (const std::exception& e) {
        return "Error showing model info: " + std::string(e.what());
    }
}

/// \brief Show the profile
/// \note The function will show the profile
/// \note The function will return the profile
/// \note "Total time" is wall clock around insert() + generate(), while every
///       other row is a narrow window inside it, so the rows do not partition
///       the run. The "Untimed" row at the bottom is the remainder, and it is
///       printed precisely because that gap used to be invisible: Qwen3.8's
///       think preamble spent ~13 s of a 24 s run in four forward() calls
///       that _shared_generate()'s DECODING_TIME.reset() then discarded, and
///       nothing in this block said so.
/// \note The four narrow rows are only comparable with Total on a single-turn
///       run. DECODING_TIME is reset at the top of every _shared_generate()
///       while PREFILL_TIME and TOTAL_TIME accumulate across turns, so a
///       multi-turn session over-reports "Untimed" by the decode time of
///       every turn but the last.
std::string AutoModel::show_profile() {
    std::stringstream ss;
    int total_tokens = this->lm_engine->get_current_context_length();
    time_utils::time_with_unit time = this->profiler_list[TOTAL_TIME].get_total_time();
    ss << "  Statistics:" << std::endl;
    ss << "    Total tokens:        " << this->get_current_context_length() << " (" << total_tokens << ")" << std::endl;
    ss << "    Total time:          " << time.first << " " << time.second << std::endl;
    time = this->profiler_list[DECODING_TIME].get_total_time();
    ss << "    Decoding time:       " << time.first << " " << time.second << std::endl;
    time = this->profiler_list[PREFILL_TIME].get_total_time();
    ss << "    Prefill time:        " << time.first << " " << time.second << std::endl;
    time = this->profiler_list[SAMPLING_TIME].get_total_time();
    ss << "    Sampling time:       " << time.first << " " << time.second << std::endl;
    time = this->profiler_list[TKOEN_ENCODE_TIME].get_total_time();
    ss << "    Token encoding time: " << time.first << " " << time.second << std::endl;
    time = this->profiler_list[TKOEN_DECODE_TIME].get_total_time();
    ss << "    Token decoding time: " << time.first << " " << time.second << std::endl;
    // Same unit for all five before subtracting: get_total_time() re_unit()s
    // each one independently, so their .first fields are not commensurable.
    const float total_us = time_utils::cast_to_us(this->profiler_list[TOTAL_TIME].get_total_time()).first;
    if (total_us > 0.0f) {
        float timed_us = 0.0f;
        for (profiler_type p : {DECODING_TIME, PREFILL_TIME, SAMPLING_TIME,
                                TKOEN_ENCODE_TIME, TKOEN_DECODE_TIME})
            timed_us += time_utils::cast_to_us(this->profiler_list[p].get_total_time()).first;
        // re_unit() only scales upward, so a negative remainder would print as
        // a seven-digit microsecond count. Scale the magnitude and put the
        // sign back: negative is not an error to hide, it is the multi-turn
        // case above announcing itself.
        const float gap_us = total_us - timed_us;
        time = time_utils::re_unit(std::make_pair(std::abs(gap_us), "us"));
        ss << "    Untimed:             " << (gap_us < 0.0f ? -time.first : time.first)
           << " " << time.second << std::endl;
    }
    ss << "    Average decoding speed:       " << this->profiler_list[DECODING_TIME].get_average_speed() << " tokens/s" << std::endl;
    ss << "    Average prefill  speed:       " << this->profiler_list[PREFILL_TIME].get_average_speed() << " tokens/s" << std::endl;
    // ss << "    Average sampling speed:       " << this->profiler_list[SAMPLING_TIME].get_average_speed() << " tokens/s" << std::endl;
    // ss << "    Average token encoding speed: " << this->profiler_list[TKOEN_ENCODE_TIME].get_average_speed() << " tokens/s" << std::endl;
    // ss << "    Average token decoding speed: " << this->profiler_list[TKOEN_DECODE_TIME].get_average_speed() << " tokens/s" << std::endl;
    // ss << "    Average overall speed:        " << this->profiler_list[TOTAL_TIME].get_average_speed() << " tokens/s" << std::endl;

    if (this->backend_) {
        ss << "    Backend:             " << this->backend_->id() << std::endl;
        const std::string detail = this->backend_->detail();
        if (!detail.empty()) {
            ss << "    Backend detail:      " << detail << std::endl;
        }
    }

    return ss.str();
}

/// \brief Get the history
/// \note The function will get the history
/// \note The function will return the history
std::pair<std::string, std::vector<int>> AutoModel::get_history() {
    std::vector<int> history = this->token_history;
    std::string all_context = this->tokenizer->decode(history);
    return std::make_pair(all_context, history);
}

/// \brief Verbose
/// \note The function will verbose
/// \note The function will print the verbose
void AutoModel::verbose() {
    std::cout << std::endl;
    int total_tokens = this->get_current_context_length();
    float prefill_speed = this->profiler_list[PREFILL_TIME].get_average_speed();
    float decoding_speed = this->profiler_list[DECODING_TIME].get_average_speed();
    time_utils::time_with_unit ttft_time = this->profiler_list[TTFT_TIME].get_total_time();
    float context_percentage = (float)total_tokens / (float)this->MAX_L * 100;
    std::cout << "Verbose: " << std::endl;
    std::cout << "  Total tokens:        " << total_tokens << " (" << std::fixed << std::setprecision(2) << context_percentage << "%)" << std::endl;
    std::cout << "  TTFT:                " << ttft_time.first << " " << ttft_time.second << std::endl;
    std::cout << "  Prefill speed:       " << std::fixed << std::setprecision(2) << prefill_speed << " tokens/s" << std::endl;
    std::cout << "  Decoding speed:      " << std::fixed << std::setprecision(2) << decoding_speed << " tokens/s" << std::endl << std::endl;
}

/// \brief Set the top-k
/// \param topk the top-k
/// \note The function will set the top-k
/// \note The function will check if the top-k is valid
void AutoModel::set_topk(int topk) {
    const int vocab_size = this->sampler->in_features;
    // top_k <= 0 turns top-k off: every token stays a candidate
    this->sampler->top_k = effective_top_k(topk, vocab_size);
}

/// \brief Set the top-p
/// \param topp the top-p
/// \note The function will set the top-p
/// \note The function will check if the top-p is valid
void AutoModel::set_topp(float topp) {
    if (topp < 0.0f || topp > 1.0f) {
        header_print("WARNING", "Top-p must be between 0.0 and 1.0");
        return;
    }
    this->sampler->top_p = topp;
}

/// \brief Set the min-p
/// \param topp the min-p
/// \note The function will set the min-p
/// \note The function will check if the min-p is valid
void AutoModel::set_minp(float minp) {
    if (minp < 0.0f || minp > 1.0f) {
        header_print("WARNING", "Min-p must be between 0.0 and 1.0");
        return;
    }
    this->sampler->min_p = minp;
}

/// \brief Set the temperature
/// \param temperature the temperature
/// \note The function will set the temperature
/// \note The function will check if the temperature is valid
void AutoModel::set_temperature(float temperature) {
    if (temperature < 0.0f) {
        header_print("WARNING", "Temperature must be greater than 0.0");
        return;
    }
    this->sampler->temperature = temperature;
}

/// \brief Set the presence penalty
/// \param presence_penalty the presence penalty
/// \note The function will set the presence penalty
/// \note The function will check if the presence penalty is valid
void AutoModel::set_presence_penalty(float presence_penalty) {
    if (presence_penalty < 0.0f) {
        header_print("WARNING", "Presence penalty must be greater than 0.0");
        return;
    }
    this->sampler->pre_penalty = presence_penalty;
}

/// \brief Set the repetition penalty
/// \param repetition_penalty the repetition penalty
/// \note The function will set the repetition penalty
/// \note The function will check if the repetition penalty is valid
void AutoModel::set_repetition_penalty(float repetition_penalty) {
    if (repetition_penalty < 0.0f) {
        header_print("WARNING", "Repetition penalty must be greater than 0.0");
        return;
    }
    if (repetition_penalty < 1.0f) {
        header_print("WARNING", "If Repetition Penalty < 1.0, it will reward previous generated tokens, which may cause infinite loop!");
    }
    this->sampler->rep_penalty = repetition_penalty;
}

/// \brief Set the frequency penalty
/// \param frequency_
void AutoModel::set_frequency_penalty(float frequency_penalty) {
    if (frequency_penalty < 0.0f) {
        header_print("WARNING", "Frequency penalty must be greater than 0.0");
        return;
    }
    this->sampler->freq_penalty = frequency_penalty;
}

void AutoModel::set_additive_penalties(std::optional<float> presence, std::optional<float> frequency) {
    const auto valid = [](std::optional<float> p) { return !p || (-2.0f <= *p && *p <= 2.0f); };
    if (!valid(presence) || !valid(frequency))
        throw std::invalid_argument("Additive penalties must be finite numbers between -2 and 2");
    if (presence) this->sampler->pre_penalty = *presence;
    if (frequency) this->sampler->freq_penalty = *frequency;
}

/// \brief Set the penalty window
/// \param penalty_window the frequency penalty window
/// \note The function will set the penalty window
/// \note The function will check if the penalty window is valid
void AutoModel::set_penalty_window(int penalty_window) {
    if (penalty_window < -1) {
        header_print("WARNING", "Penalty window must be -1 (the whole reply), 0 (off) or more");
        return;
    }
    this->sampler->set_repeat_last_n(penalty_window == -1
        ? std::numeric_limits<size_t>::max()
        : static_cast<size_t>(penalty_window));
}

/// \brief Restart sampling from a seed
/// \param seed the seed
/// \note The penalty window is emptied too: it can still hold the previous
///       reply, and then the same request and seed would sample differently.
void AutoModel::set_seed(uint64_t seed) {
    this->sampler->set_seed(seed);
    this->sampler->reset_penalties();
    this->seeded_request_ = true;
}

/// \brief Start the ttft timer
/// \note The function will start the ttft timer
/// \note The function will reset the ttft timer
void AutoModel::start_ttft_timer() {
    this->profiler_list[TTFT_TIME].reset();
    this->profiler_list[TTFT_TIME].start();
}

/// \brief Stop the ttft timer
/// \note The function will stop the ttft timer
/// \note The function will check if the ttft timer is valid
void AutoModel::stop_ttft_timer() {
    this->profiler_list[TTFT_TIME].stop(1);
}

/// \brief Reset the total timer
/// \note The function will reset the total timer
/// \note The function will check if the total timer is valid
void AutoModel::reset_total_timer() {
    this->profiler_list[TOTAL_TIME].reset();
}

/// \brief Start the total timer
/// \note The function will start the total timer
/// \note The function will check if the total timer is valid
void AutoModel::start_total_timer() {
    this->profiler_list[TOTAL_TIME].start();
}

/// \brief Stop the total timer
/// \note The function will stop the total timer
/// \note The function will check if the total timer is valid
void AutoModel::stop_total_timer() {
    this->profiler_list[TOTAL_TIME].stop(this->total_tokens, true);
}
