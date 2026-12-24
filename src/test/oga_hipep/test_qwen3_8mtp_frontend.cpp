// Copyright (c) 2026 Advanced Micro Devices, Inc.
// Portions of this file consist of AI-generated content.

/// \file test_qwen3_8mtp_frontend.cpp
/// \brief a prompt Qwen3_8MTP refuses for its length leaves the engine and the conversation as they were
/// \note Qwen3_8MTP prefills the whole rendered prompt, think preamble included. A capacity check that leaves the
///       preamble out lets a prompt at the limit through; the request then fails in _shared_insert, after a prefix
///       slot has already replaced the live context, while the checkpoint still describes the conversation before it.

#include <AutoModel/model_backend.hpp>
#include <AutoModel/modeling_qwen3_8mtp.hpp>
#include <tensor_utils/safe_tensors.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <iostream>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace flm::backend {
void register_builtin_backends(BackendRegistry&) {}
}  // namespace flm::backend

namespace {

constexpr int kVocab = 64;
constexpr int kEos = 8;
constexpr int kUserMarker = 5;
constexpr std::size_t kContext = 64;
constexpr std::size_t kHead = 16;
std::vector<int> g_prompt;

/// \brief a saved context of FakeEngine
struct FakeState {
    std::vector<int> rows;
    int kv_from = 0;
};

/// \brief keeps one K/V row per token: `rows` is the buffer, the first `position` of them are live
/// \note Like a real engine, restore() only moves the position back. It does not bring back rows that another
///       context has overwritten.
class FakeEngine final : public causal_lm {
public:
    buffer<bf16> forward(int token) override {
        calls.push_back("forward");
        Append({token});
        return buffer<bf16>(kVocab);
    }
    buffer<bf16> prefill(std::vector<int>& tokens, void*) override {
        calls.push_back("prefill");
        Append(tokens);
        return buffer<bf16>(kVocab);
    }
    void set_context_length(int value) override { position = static_cast<std::size_t>(value); }
    void load_weights(Q4NX&) override {}
    void update_max_length(std::uint32_t) override {}
    void clear_context() override {
        calls.push_back("clear");
        rows.clear();
        position = 0;
    }
    buffer<bf16> get_k_cache(int, int) override { return buffer<bf16>(1); }
    buffer<bf16> get_v_cache(int, int) override { return buffer<bf16>(1); }
    int get_current_context_length() override { return static_cast<int>(position); }
    int checkpoint() override {
        saved = position;
        return static_cast<int>(position);
    }
    int restore() override {
        calls.push_back("restore");
        if (!saved) return -1;
        position = *saved;
        return static_cast<int>(position);
    }

    int WriteRows(const FakeState& state, const char* call) {
        calls.push_back(call);
        rows.resize(std::max(rows.size(), state.rows.size()));
        std::copy(state.rows.begin(), state.rows.end(), rows.begin());
        return static_cast<int>(state.rows.size());
    }
    int WriteState(const FakeState& state) {
        position = state.rows.size();
        return WriteRows(state, "state_write");
    }
    std::vector<int> Live() const { return {rows.begin(), rows.begin() + static_cast<std::ptrdiff_t>(position)}; }

    std::vector<std::string> calls;
    std::vector<int> rows;
    std::size_t position = 0;
    std::optional<std::size_t> saved;

private:
    void Append(const std::vector<int>& tokens) {
        if (position + tokens.size() > kContext) throw std::runtime_error("fake engine: past the end of the context");
        rows.resize(position);
        rows.insert(rows.end(), tokens.begin(), tokens.end());
        position = rows.size();
    }
};

FakeState* AsState(flm_state* state) { return reinterpret_cast<FakeState*>(state); }
const FakeState* AsState(const flm_state* state) { return reinterpret_cast<const FakeState*>(state); }
/// \note The table's `void* engine` is the causal_lm* _prefix_attach was given, as in the engine libraries.
FakeEngine& AsEngine(void* engine) { return static_cast<FakeEngine&>(*static_cast<causal_lm*>(engine)); }

const flm_state_api* FakeStateApi() {
    static const flm_state_api api = {
        FLM_STATE_API_VERSION, sizeof(flm_state_api),
        [](void*) { return reinterpret_cast<flm_state*>(new FakeState); },
        [](flm_state* state) { delete AsState(state); },
        [](void* engine, flm_state* state, int kv_from) {
            AsState(state)->rows = AsEngine(engine).Live();
            AsState(state)->kv_from = kv_from;
            return static_cast<int>(AsState(state)->rows.size());
        },
        [](void* engine, const flm_state* state) { return AsEngine(engine).WriteState(*AsState(state)); },
        [](void* engine, const flm_state* state) { return AsEngine(engine).WriteRows(*AsState(state), "state_write_kv"); },
        [](const flm_state* state) { return static_cast<int>(AsState(state)->rows.size()); },
        [](const flm_state* state) { return AsState(state)->kv_from; },
        [](const flm_state*, int length, int from) { return static_cast<std::size_t>(std::max(length - from, 0)); },
        nullptr, nullptr};
    return &api;
}

class FakeFlmBackend final : public flm::backend::ModelBackend {
public:
    causal_lm& engine() override { return engine_; }
    std::string id() const override { return flm::backend::kFlmBackendId; }
    FakeEngine& fake_engine() { return engine_; }

private:
    FakeEngine engine_;
};

class Harness final : public Qwen3_8MTP {
public:
    Harness(bool think, bool slots) : Qwen3_8MTP(nullptr) {
        auto backend = std::make_unique<FakeFlmBackend>();
        engine_ = &backend->fake_engine();
        backend_ = std::move(backend);
        lm_engine = &backend_->engine();
        tokenizer = std::make_unique<Tokenizer>("");
        sampler_config config;
        sampler = std::make_unique<Sampler>(kVocab, config);
        MAX_L = static_cast<std::uint32_t>(kContext);
        eos_token_ids = {kEos};
        bos_token_id = -1;
        has_bos_token = false;
        log_raw_output = false;
        configure_parameter("enable_think", think);
        if (slots) {
            // as load_model() sets it up, with a boundary short enough for these prompts
            prefix_cache_.boundary_only = true;
            prefix_cache_.configure(1, 4, -1, 1);
            prefix_cache_.head_align = 1;
            prefix_cache_.attach(lm_engine, FakeStateApi());
        }
    }
    std::string apply_chat_template(nlohmann::ordered_json&, nlohmann::ordered_json, bool) override {
        return "fake rendered prompt";
    }

    FakeEngine& engine() const { return *engine_; }
    const std::vector<int>& history() const { return token_history; }
    std::size_t held() const { return total_tokens; }

private:
    FakeEngine* engine_{};
};

void Require(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}

/// \brief a system head of kHead tokens all equal to `system`, then one user turn, `length` tokens in all
std::vector<int> Prompt(int system, int user, std::size_t length) {
    std::vector<int> prompt(kHead, system);
    prompt.push_back(kUserMarker);
    prompt.resize(length, user);
    return prompt;
}

chat_meta_info_t Insert(Harness& model, const std::vector<int>& prompt) {
    g_prompt = prompt;
    chat_meta_info_t meta;
    meta.max_prefill_len = 64;
    meta.restore_allowed = true;
    lm_uniform_input_t input;
    input.prompt = "prompt";
    Require(model.insert(meta, input), "a prompt that fits was refused");
    return meta;
}

/// \brief conversation B, then conversation A; a prompt of B at or past the limit; then A's next turn
/// \param slots whether B's system head sits in a prefix slot, so that B's second prompt would resume from it
void ARefusedPromptLeavesTheConversationAlone(bool think, bool slots) {
    const std::size_t preamble = think ? 2 : 4;
    for (std::size_t length = kContext; length < kContext + preamble; ++length) {
        const std::string at = " (prompt of " + std::to_string(length) + " tokens)";
        Harness model(think, slots);
        Insert(model, Prompt(11, 12, 24));
        const std::vector<int> a = Prompt(21, 22, 24);
        Insert(model, a);
        Require(model.engine().Live() == a, "the engine does not hold conversation A" + at);
        const std::vector<int> history = model.history();
        const std::size_t held = model.held();
        model.engine().calls.clear();

        bool refused = false;
        try {
            Insert(model, Prompt(11, 13, length));
        } catch (const ModelRequestError& error) {
            refused = true;
            Require(error.http_code() == 400 && !error.session_cleared(), "wrong error for a prompt past the limit" + at);
        }
        Require(refused, "a prompt past the limit was accepted" + at);
        std::string calls;
        for (const auto& call : model.engine().calls) calls += " " + call;
        const bool kept = model.history() == history && model.held() == held;

        // A goes on from the checkpoint: only its new tokens run, on A's own rows
        std::vector<int> next = a;
        next.insert(next.end(), 4, 23);
        const chat_meta_info_t meta = Insert(model, next);
        Require(model.engine().Live() == next, "conversation A continued on rows of another conversation" + at);
        Require(meta.cached_prompt_tokens == static_cast<int>(a.size()), "conversation A did not resume from its checkpoint" + at);

        Require(calls.empty(), "a refused prompt touched the engine:" + calls + at);
        Require(kept, "a refused prompt changed the token history" + at);
    }
}

/// \brief the slot path is really taken, and the longest prompt that fits still runs
void TheLongestPromptThatFitsResumesFromTheSlot(bool think) {
    Harness model(think, true);
    Insert(model, Prompt(11, 12, 24));
    Insert(model, Prompt(21, 22, 24));
    model.engine().calls.clear();
    const std::vector<int> longest = Prompt(11, 13, kContext - 1);
    const chat_meta_info_t meta = Insert(model, longest);
    Require(!model.engine().calls.empty() && model.engine().calls.front() == "state_write",
            "the prompt did not resume from the saved head");
    Require(meta.cached_prompt_tokens == static_cast<int>(kHead), "wrong number of cached tokens");
    Require(model.engine().Live() == longest, "the engine does not hold the whole prompt");
}

}  // namespace

Tokenizer::Tokenizer(const std::string&) { is_doubled_encoded = false; }
Tokenizer::~Tokenizer() = default;
std::vector<int> Tokenizer::encode(const std::string& text) {
    return text == "<|im_start|>user" ? std::vector<int>{kUserMarker} : g_prompt;
}
std::string Tokenizer::decode(const std::vector<int>&) { return "decoded"; }
std::string Tokenizer::run_time_decoder(int token) { return "t" + std::to_string(token); }

Sampler::Sampler(int features, sampler_config& config)
    : in_features(features), rep_penalty(config.rep_penalty), freq_penalty(config.freq_penalty),
      pre_penalty(config.pre_penalty), top_k(config.top_k), top_p(config.top_p),
      min_p(config.min_p), temperature(config.temperature), total_tokens(0),
      repeat_last_n(config.repeat_last_n),
      use_optimized_sampling(config.use_optimized_sampling) {
    logits.resize(1);
    counters.resize(1);
    token_positions.resize(1, -1);
}
void Sampler::reset_penalties() {}
void Sampler::set_seed(uint64_t) {}
void Sampler::set_repeat_last_n(size_t n) { repeat_last_n = n; }
int Sampler::sample(buffer<bf16>&, const std::vector<uint32_t>*, sample_logprobs_t*) { return 7; }
int Sampler::sample(const float*, const std::vector<uint32_t>*, sample_logprobs_t*) { return 7; }
int Sampler::argmax(const float*, int, const std::vector<uint32_t>*) { return 0; }

SafeTensors::~SafeTensors() = default;

namespace utils {
std::string get_executable_directory() { return std::filesystem::current_path().string(); }
}  // namespace utils

ImageMemoryPool::ImageMemoryPool(size_t max_cached_per_size) : max_cached_per_size_(max_cached_per_size) {}
ImageReader::ImageReader(size_t) {}
ImageReader::~ImageReader() = default;

int main() {
    int failures = 0;
    const auto run = [&failures](const char* name, const std::function<void()>& test) {
        try {
            test();
            std::cout << "PASS " << name << '\n';
        } catch (const std::exception& error) {
            ++failures;
            std::cerr << "FAIL " << name << ": " << error.what() << '\n';
        }
    };
    run("longest prompt resumes from the slot, thinking off", [] { TheLongestPromptThatFitsResumesFromTheSlot(false); });
    run("longest prompt resumes from the slot, thinking on", [] { TheLongestPromptThatFitsResumesFromTheSlot(true); });
    run("refused prompt with a saved slot, thinking off", [] { ARefusedPromptLeavesTheConversationAlone(false, true); });
    run("refused prompt with a saved slot, thinking on", [] { ARefusedPromptLeavesTheConversationAlone(true, true); });
    run("refused prompt without slots, thinking off", [] { ARefusedPromptLeavesTheConversationAlone(false, false); });
    run("refused prompt without slots, thinking on", [] { ARefusedPromptLeavesTheConversationAlone(true, false); });
    if (failures == 0) std::cout << "Qwen3.8 MTP frontend regression tests passed\n";
    return failures == 0 ? 0 : 1;
}
