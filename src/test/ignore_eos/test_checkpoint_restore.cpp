/// \file test_checkpoint_restore.cpp
/// \brief Regression tests for AutoModel::_restore_checkpoint() (issue #744).
///        When lm_engine->restore() returns -1 ("No valid checkpoint to restore"),
///        AutoModel must NOT assign -1 to uint32_t total_tokens (wrapping to UINT32_MAX
///        and causing a spurious "Max length reached" 400 error in _shared_insert),
///        and must keep total_tokens synchronized with token_history. CPU only, no NPU.
#include "AutoModel/automodel.hpp"

#include <cstdio>
#include <memory>
#include <string>
#include <vector>

Tokenizer::Tokenizer(const std::string&) : is_doubled_encoded(false) {}
Tokenizer::~Tokenizer() = default;
std::vector<int> Tokenizer::encode(const std::string&) { return {}; }
std::string Tokenizer::decode(const std::vector<int>&) { return {}; }
std::string Tokenizer::run_time_decoder(int) { return {}; }

namespace flm::backend {
void register_builtin_backends(BackendRegistry&) {}
}

namespace {

int failures = 0;

#define CHECK(cond)                                                                      \
    do {                                                                                 \
        if (!(cond)) {                                                                   \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);         \
            ++failures;                                                                  \
        }                                                                                \
    } while (0)

class fake_causal_lm : public causal_lm {
public:
    explicit fake_causal_lm(size_t vocab) : vocab_(vocab) {}

    buffer<bf16> forward(int) override {
        ++ctx_len_;
        return make_logits();
    }

    buffer<bf16> prefill(std::vector<int>& ids, void* = nullptr) override {
        ctx_len_ += static_cast<int>(ids.size());
        ++prefill_calls_;
        last_prefill_len_ = ids.size();
        return make_logits();
    }

    void set_context_length(int L) override { ctx_len_ = L; }
    void load_weights(Q4NX&) override {}
    void update_max_length(uint32_t) override {}

    void clear_context() override {
        ctx_len_ = 0;
        has_checkpoint_ = false;
        checkpoint_len_ = -1;
        ++clear_calls_;
    }

    buffer<bf16> get_k_cache(int, int) override { return buffer<bf16>(1); }
    buffer<bf16> get_v_cache(int, int) override { return buffer<bf16>(1); }
    int get_current_context_length() override { return ctx_len_; }

    int checkpoint() override {
        has_checkpoint_ = true;
        checkpoint_len_ = ctx_len_;
        return checkpoint_len_;
    }

    int restore() override {
        if (force_restore_return_.has_value()) {
            const int r = *force_restore_return_;
            if (r >= 0) ctx_len_ = r;
            return r;
        }
        if (!has_checkpoint_) {
            return -1;
        }
        ctx_len_ = checkpoint_len_;
        return ctx_len_;
    }

    void invalidate_checkpoint() {
        has_checkpoint_ = false;
        checkpoint_len_ = -1;
    }

    void force_restore_return(int val) { force_restore_return_ = val; }
    void clear_forced_restore() { force_restore_return_.reset(); }

    int clear_calls() const { return clear_calls_; }
    int prefill_calls() const { return prefill_calls_; }
    size_t last_prefill_len() const { return last_prefill_len_; }

private:
    buffer<bf16> make_logits() const {
        buffer<bf16> y(vocab_);
        for (size_t i = 0; i < vocab_; ++i) y[i] = bf16(0.0f);
        if (vocab_ > 1) y[1] = bf16(5.0f);
        return y;
    }

    size_t vocab_;
    int ctx_len_ = 0;
    bool has_checkpoint_ = false;
    int checkpoint_len_ = -1;
    std::optional<int> force_restore_return_;
    int clear_calls_ = 0;
    int prefill_calls_ = 0;
    size_t last_prefill_len_ = 0;
};

class restore_probe : public AutoModel {
public:
    explicit restore_probe(fake_causal_lm* eng, uint32_t max_l = 1024, int vocab = 64)
        : AutoModel(nullptr, "checkpoint-restore-test") {
        this->lm_engine = eng;
        this->MAX_L = max_l;
        this->bos_token_id = -1;
        sampler_config cfg;
        cfg.top_k = 1;
        cfg.top_p = 1.0f;
        cfg.min_p = 0.0f;
        cfg.temperature = 0.0f;
        cfg.rep_penalty = 1.0f;
        cfg.freq_penalty = 0.0f;
        cfg.pre_penalty = 0.0f;
        cfg.repeat_last_n = 0;
        this->sampler = std::make_unique<Sampler>(vocab, cfg);
    }

    std::string generate(chat_meta_info_t&, int, std::ostream&, std::function<bool()>) override {
        return {};
    }
    bool insert(chat_meta_info_t&, lm_uniform_input_t&, std::function<bool()>) override {
        return false;
    }
    std::string generate_with_prompt(chat_meta_info_t&, lm_uniform_input_t&, int, std::ostream&) override {
        return {};
    }
    std::string apply_chat_template(nlohmann::ordered_json&, nlohmann::ordered_json, bool) override {
        return {};
    }

    bool run_single_checkpoint_turn(chat_meta_info_t& meta, std::vector<int> tokens) {
        if (meta.restore_allowed) {
            this->_restore_checkpoint();
        }
        const bool ok = this->_shared_insert(meta, tokens, [] { return false; }, nullptr);
        if (ok) {
            this->_checkpoint_history();
            this->lm_engine->checkpoint();
        }
        return ok;
    }

    bool call_restore_checkpoint() { return this->_restore_checkpoint(); }
    void corrupt_total_tokens(uint32_t v) { this->total_tokens = v; }
    void set_stale_checkpoint_his(std::vector<int> h) { this->checkpoint_his = std::move(h); }
    uint32_t get_total_tokens() const { return this->total_tokens; }
    const std::vector<int>& get_token_history() const { return this->token_history; }
};

/// Case 1 (issue #744 primary repro):
/// Fresh engine with no valid checkpoint (restore() returns -1) and restore_allowed == true.
/// Previously, total_tokens wrapped to 0xFFFFFFFF (4294967295) and _shared_insert() rejected
/// the prompt with HTTP 400 "Max length reached".
void test_restore_negative_on_fresh_engine() {
    fake_causal_lm eng(64);
    restore_probe model(&eng, /*max_l=*/1024);

    chat_meta_info_t meta;
    meta.restore_allowed = true;
    const std::vector<int> prompt = {10, 11, 12, 13, 14};

    const bool ok = model.run_single_checkpoint_turn(meta, prompt);
    CHECK(ok);
    CHECK(meta.error_code == 0);
    CHECK(model.get_total_tokens() == prompt.size());
    CHECK(model.get_token_history() == prompt);
    CHECK(eng.get_current_context_length() == static_cast<int>(prompt.size()));
}

/// Case 2 (multi-turn tool call where turn 2 hits restore() == -1 after turn 1):
/// Turn 1 prefills and checkpoints; then checkpoint becomes invalid (e.g. cleared/evicted)
/// while live KV cache still holds turn 1's tokens. Turn 2 extends the conversation with
/// tool result tokens; restore() returns -1, and turn 2 must still succeed without
/// wrapping total_tokens or clobbering token_history with stale checkpoint_his.
void test_restore_negative_preserves_live_prefix_or_recovers() {
    fake_causal_lm eng(64);
    restore_probe model(&eng, /*max_l=*/1024);

    chat_meta_info_t meta1;
    meta1.restore_allowed = false;
    const std::vector<int> turn1 = {1, 2, 3, 4, 5};
    CHECK(model.run_single_checkpoint_turn(meta1, turn1));
    CHECK(model.get_total_tokens() == 5u);

    // Simulate missing/invalid checkpoint on turn 2 with a stale checkpoint_his.
    eng.invalidate_checkpoint();
    model.set_stale_checkpoint_his({99, 98, 97});

    chat_meta_info_t meta2;
    meta2.restore_allowed = true;
    const std::vector<int> turn2 = {1, 2, 3, 4, 5, 6, 7, 8};
    const bool ok = model.run_single_checkpoint_turn(meta2, turn2);
    CHECK(ok);
    CHECK(meta2.error_code == 0);
    CHECK(model.get_total_tokens() == turn2.size());
    CHECK(model.get_token_history() == turn2);
    CHECK(eng.last_prefill_len() == 3u); // reused live 5-token prefix!

    // Now test a diverged turn 3 with restore() == -1: must clear and prefill cleanly.
    eng.invalidate_checkpoint();
    chat_meta_info_t meta3;
    meta3.restore_allowed = true;
    const std::vector<int> turn3 = {1, 2, 99, 100};
    CHECK(model.run_single_checkpoint_turn(meta3, turn3));
    CHECK(meta3.error_code == 0);
    CHECK(model.get_total_tokens() == turn3.size());
    CHECK(model.get_token_history() == turn3);
}

/// Case 3: restore() returns -1 while total_tokens is out of sync with token_history.
/// _restore_checkpoint() must clear live context so _shared_insert() starts cleanly from 0.
void test_restore_negative_resets_desynced_state() {
    fake_causal_lm eng(64);
    restore_probe model(&eng, /*max_l=*/1024);

    chat_meta_info_t meta1;
    meta1.restore_allowed = false;
    CHECK(model.run_single_checkpoint_turn(meta1, {1, 2, 3, 4}));

    eng.invalidate_checkpoint();
    model.corrupt_total_tokens(999); // desync from token_history.size() == 4
    const int clears_before = eng.clear_calls();

    CHECK(!model.call_restore_checkpoint());
    CHECK(eng.clear_calls() == clears_before + 1);
    CHECK(model.get_total_tokens() == 0u);
    CHECK(model.get_token_history().empty());

    chat_meta_info_t meta2;
    meta2.restore_allowed = true;
    const std::vector<int> turn2 = {1, 2, 3, 4, 5, 6};
    CHECK(model.run_single_checkpoint_turn(meta2, turn2));
    CHECK(model.get_total_tokens() == turn2.size());
}

/// Case 4: Valid checkpoint restore (restore_idx >= 0 matching checkpoint_his.size())
/// restores total_tokens and token_history so turn 2 reuses the checkpointed prefix.
void test_restore_valid_checkpoint() {
    fake_causal_lm eng(64);
    restore_probe model(&eng, /*max_l=*/1024);

    chat_meta_info_t meta1;
    meta1.restore_allowed = false;
    CHECK(model.run_single_checkpoint_turn(meta1, {10, 20, 30, 40}));
    CHECK(model.get_total_tokens() == 4u);

    // Simulate decode advancing live state past checkpoint.
    eng.set_context_length(9);
    model.corrupt_total_tokens(9);

    chat_meta_info_t meta2;
    meta2.restore_allowed = true;
    const std::vector<int> turn2 = {10, 20, 30, 40, 50, 60};
    CHECK(model.run_single_checkpoint_turn(meta2, turn2));
    CHECK(model.get_total_tokens() == 6u);
    CHECK(eng.last_prefill_len() == 2u);
}

/// Case 5: restore() returns >= 0 that disagrees with checkpoint_his.size().
/// Must clear live context cleanly rather than leaving total_tokens != token_history.size().
void test_restore_length_mismatch_clears_context() {
    fake_causal_lm eng(64);
    restore_probe model(&eng, /*max_l=*/1024);

    chat_meta_info_t meta1;
    meta1.restore_allowed = false;
    CHECK(model.run_single_checkpoint_turn(meta1, {10, 20, 30, 40}));

    eng.force_restore_return(2); // engine claims 2, checkpoint_his has 4
    const int clears_before = eng.clear_calls();
    CHECK(!model.call_restore_checkpoint());
    CHECK(eng.clear_calls() == clears_before + 1);
    CHECK(model.get_total_tokens() == 0u);
    CHECK(model.get_token_history().empty());

    eng.clear_forced_restore();
    chat_meta_info_t meta2;
    meta2.restore_allowed = true;
    const std::vector<int> turn2 = {10, 20, 30, 40, 50};
    CHECK(model.run_single_checkpoint_turn(meta2, turn2));
    CHECK(model.get_total_tokens() == turn2.size());
}

} // namespace

int main() {
    test_restore_negative_on_fresh_engine();
    test_restore_negative_preserves_live_prefix_or_recovers();
    test_restore_negative_resets_desynced_state();
    test_restore_valid_checkpoint();
    test_restore_length_mismatch_clears_context();
    if (failures > 0) {
        std::fprintf(stderr, "%d check(s) failed\n", failures);
        return 1;
    }
    std::printf("test_checkpoint_restore: all checks passed\n");
    return 0;
}
