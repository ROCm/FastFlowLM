/// \file backend.cpp
/// \brief Exercise FLM's actual engine ABI and sampler with a deterministic host step.
#include "models/qwen4/adaptive/backend.hpp"
#include "modules/sampler.hpp"
#include "../phi4_core/test_support.hpp"

#include <limits>

namespace {
using namespace flm::qwen4::adaptive;

struct Generation {
    TextPlans ids{1, 2, 3, 4, 33};
    Assessment status{Condition::Normal, Refusal::None, {}, 0, 0};
    std::optional<Assessment> decode;
    std::vector<float> row = std::vector<float>(kStoredRows, -10.f);
    int runs = 0, heads = 0, checks = 0;
    size_t past = 0;
    uint32_t state = 0;
    Drain result = Drain::Complete;
    bool bad_row = false, hard = false, near_tie = false;
    std::stop_source* stop_after = nullptr;

    bool hard_stopped() const { return hard; }
    TextPlans plans() const { return ids; }
    void check_current() const {}
    Assessment check(Phase phase) {
        ++checks;
        return phase == Phase::Decode && decode ? *decode : status;
    }
    Drain run(const TextStep& step, Condition pressure, std::stop_token stop) {
        TEST_REQUIRE(!stop.stop_requested() && pressure == status.pressure);
        TEST_REQUIRE(step.plan == ids.select(step.phase, step.input().size()));
        TEST_REQUIRE(!step.past || step.past == past);
        if (!step.past) state = 0;
        state = state * 11 + static_cast<uint32_t>(step.plan);
        for (int id : step.input()) state = state * 31 + static_cast<uint32_t>(id);
        past = step.tokens.size();
        ++runs;
        if (stop_after) stop_after->request_stop();
        if (step.logits && result == Drain::Complete) {
            TEST_REQUIRE(!step.replay);
            std::fill(row.begin(), row.end(), -10.f);
            row[state % 10000] = 4.f;
            row.back() = 1000.f;
            if (near_tie) {
                row[1] = step.phase == Phase::Prefill ? 5.f : 6.f;
                row[7] = row[1] + 0.001f;
            }
            if (bad_row) row[1] = std::numeric_limits<float>::infinity();
            ++heads;
        }
        return result;
    }
    std::span<const float> logits() const { return row; }
};

struct Fixture {
    std::unique_ptr<Generation> owner = std::make_unique<Generation>();
    Generation& gen = *owner;
    TextBackend<Generation> service{std::move(owner)};
    flm::backend::ModelBackend& backend = service;
    causal_lm& engine = backend.engine();
};

void contract() {
    Fixture f;
    const auto traits = f.service.traits();
    TEST_REQUIRE(!traits.needs_npu_device && !traits.needs_npu_xclbin && !traits.supports_preemption);
    TEST_REQUIRE(traits.max_context_length == 2048 && !traits.features.bits);
    TEST_REQUIRE(f.backend.id() == "adaptive-moe" && f.backend.supports_state());
    TEST_REQUIRE(f.backend.max_decode_length() == traits.max_context_length);
    TEST_REQUIRE(!f.engine.supports_speculation() && !f.backend.supports_preemption());
    TEST_REQUIRE(!f.backend.forwards_past_eos() && !f.backend.keeps_state_on_restore());
    TEST_REQUIRE(!f.backend.matches_token_prefixes() && !f.backend.reused_tokens());
    TEST_REQUIRE(f.backend.forced_eos_ids().value() == std::vector<int>{248046});
    TEST_REQUIRE(!f.backend.forced_bos_id());
    f.engine.update_max_length(2048);
    RequireThrows<std::invalid_argument>([&] { f.engine.update_max_length(4096); });
    RequireThrows<std::logic_error>([&] { f.engine.get_k_cache(0, 0); });
    RequireThrows<std::logic_error>([&] { f.engine.get_v_cache(0, 0); });
    RequireThrows<std::logic_error>([&] { f.engine.set_context_length(1); });
    std::vector<int> ids{12, 13};
    RequireThrows<std::logic_error>([&] { f.engine.prefill(ids); });
    RequireThrows<std::logic_error>([&] { f.engine.forward(1); });
    f.service.begin({ids, 1}, {});
    RequireThrows<std::logic_error>([&] { f.service.begin({ids, 1}, {}); });
    f.backend.skip_next_logits();
    RequireThrows<std::invalid_argument>([&] { f.engine.prefill(ids, &f); });
    ids[1] = 14;
    RequireThrows<std::invalid_argument>([&] { f.engine.prefill(ids); });
    TEST_REQUIRE(!f.gen.runs && !f.engine.get_current_context_length());
    ids[1] = 13;
    TEST_REQUIRE(f.engine.prefill(ids).size() == kTextRows);
    RequireThrows<std::logic_error>([&] { f.engine.forward(1); });
    f.service.finish();
    TEST_REQUIRE(f.gen.heads == 1 && f.engine.get_current_context_length() == 2);
}

void rounded_row() {
    Fixture f;
    f.gen.near_tie = true;
    std::vector<int> ids{12, 13};
    f.service.begin({ids, 2}, {});
    const auto check = [](const buffer<bf16>& row, float expected) {
        TEST_REQUIRE(row.size() == kTextRows);
        TEST_REQUIRE(float(row[1]) == expected && float(row[7]) == expected);
    };
    check(f.engine.prefill(ids), 5.f);
    check(f.engine.forward(1), 6.f);
    f.service.finish();
}

void replay() {
    Fixture f;
    sampler_config config;
    config.top_k = 1;
    config.repeat_last_n = 0;
    config.has_rng_seed = true;
    Sampler sampler(kTextRows, config);
    std::vector<int> ids(34, 17);
    f.service.begin({ids, 3}, {});
    f.backend.expect_prefill(ids);
    f.backend.skip_next_logits();
    std::vector<int> chunk(33, 17), last{17};
    TEST_REQUIRE(!f.engine.prefill(chunk).size() && !f.gen.heads);
    RequireThrows<std::logic_error>([&] { f.engine.checkpoint(); });
    auto row = f.engine.prefill(last);
    const auto first = sampler.sample(row);
    TEST_REQUIRE(first == static_cast<int>(f.gen.state % 10000) && f.engine.checkpoint() == 34);
    TEST_REQUIRE(f.gen.heads == 1 && f.gen.runs == 2);
    auto next = f.engine.forward(first);
    TEST_REQUIRE(sampler.sample(next) == static_cast<int>(f.gen.state % 10000));
    TEST_REQUIRE(f.engine.get_current_context_length() == 35);
    f.service.finish();

    auto more = ids;
    more.insert(more.end(), {first, 41});
    f.service.begin({more, 1}, {});
    TEST_REQUIRE(!f.service.should_restore());
    std::vector<int> suffix{41};
    f.engine.prefill(suffix);
    TEST_REQUIRE(!f.backend.replayed_tokens());
    f.service.finish();

    ids.push_back(29);
    f.service.begin({ids, 1}, {});
    TEST_REQUIRE(f.service.should_restore() && f.engine.restore() == 34);
    const auto before = f.backend.replayed_tokens();
    TEST_REQUIRE(before == 0 && f.gen.runs == 4);
    suffix[0] = 29;
    auto restored = f.engine.prefill(suffix);
    const auto token = sampler.sample(restored);
    const auto restored_state = f.gen.state;
    const std::vector<bf16> saved(restored.begin(), restored.end());
    TEST_REQUIRE(f.backend.replayed_tokens() - before == 34 && f.gen.heads == 4 && f.gen.runs == 7);
    f.service.finish();
    f.engine.clear_context();
    TEST_REQUIRE(!f.engine.get_current_context_length());
    f.service.begin({ids, 1}, {});
    ids.pop_back();
    f.backend.skip_next_logits();
    f.engine.prefill(ids);
    auto uninterrupted = f.engine.prefill(suffix);
    TEST_REQUIRE(f.gen.state == restored_state && uninterrupted.size() == saved.size());
    TEST_REQUIRE(std::memcmp(saved.data(), uninterrupted.data(), saved.size() * sizeof(bf16)) == 0);
    TEST_REQUIRE(sampler.sample(uninterrupted) == token && f.backend.replayed_tokens() == 34);
    f.service.finish();
}

void replay_admission() {
    Fixture f;
    std::vector<int> ids{10, 11};
    f.service.begin({ids, 2}, {});
    f.engine.prefill(ids);
    f.engine.forward(12);
    f.service.finish();
    // A live continuation takes a new prompt checkpoint containing an
    // original decode row, then diverges from the next requested suffix.
    ids.insert(ids.end(), {12, 13});
    f.service.begin({ids, 2}, {});
    std::vector<int> suffix{13};
    f.engine.prefill(suffix);
    TEST_REQUIRE(f.engine.checkpoint() == 4);
    f.engine.forward(14);
    f.service.finish();
    ids.push_back(15);
    f.gen.decode = Assessment{Condition::Critical, Refusal::Stale, {}, 0, 0};
    const auto before = f.gen.state;
    RequireThrows<TextRefused>([&] { f.service.begin({ids, 1}, {}); });
    TEST_REQUIRE(f.engine.get_current_context_length() == 5 && f.gen.runs == 4);
    TEST_REQUIRE(f.gen.state == before && !f.service.replayed_tokens());
    // Keeping a longer live prefix does not replay that checkpoint.
    auto live = ids;
    live.back() = 14;
    live.push_back(16);
    f.service.begin({live, 1}, {});
    TEST_REQUIRE(!f.service.should_restore());
    suffix[0] = 16;
    f.engine.prefill(suffix);
    f.service.finish();
    TEST_REQUIRE(f.gen.runs == 5 && !f.service.replayed_tokens());
    f.gen.decode.reset();
    f.service.begin({ids, 1}, {});
    TEST_REQUIRE(f.service.should_restore());
    f.gen.decode = Assessment{Condition::Critical, Refusal::MissingSample, {}, 0, 0};
    RequireThrows<TextRefused>([&] { f.engine.restore(); });
    TEST_REQUIRE(f.engine.get_current_context_length() == 6 && f.gen.runs == 5);
    f.gen.decode.reset();
    TEST_REQUIRE(f.engine.restore() == 4);
    suffix[0] = 15;
    f.engine.prefill(suffix);
    f.service.finish();
    TEST_REQUIRE(f.service.replayed_tokens() == 4 && f.gen.runs == 9 && f.gen.heads == 6);
}

void between_calls() {
    Fixture f;
    std::vector<int> ids{10, 11}, first{10};
    f.service.begin({ids, 3}, {});
    f.backend.skip_next_logits();
    f.engine.prefill(first);
    f.service.abort();
    TEST_REQUIRE(!f.engine.get_current_context_length());
    RequireThrows<std::logic_error>([&] { f.engine.prefill(ids); });
    f.service.begin({ids, 3}, {});
    f.engine.prefill(ids);
    RequireThrows<std::logic_error>([&] { f.engine.forward(248046); });
    TEST_REQUIRE(f.gen.heads == 1 && f.gen.runs == 2);
    f.service.finish();
    f.service.begin({ids, 1}, {});
    TEST_REQUIRE(!f.service.should_restore());
    RequireThrows<std::invalid_argument>([&] { f.engine.prefill(ids); });
    f.engine.clear_context();
    f.engine.prefill(ids);
    TEST_REQUIRE(f.gen.heads == 2 && !f.backend.replayed_tokens());
    f.service.finish();
}

void admission() {
    Fixture f;
    std::vector<int> ids(2047, 4);
    RequireThrows<std::invalid_argument>([&] { f.service.begin({ids, 2}, {}); });
    RequireThrows<std::invalid_argument>([&] { f.service.begin({{kTextRows}, 1}, {}); });
    RequireThrows<std::invalid_argument>([&] { f.service.begin({{}, 1}, {}); });
    TEST_REQUIRE(!f.gen.checks);
    f.gen.status = {Condition::Critical, Refusal::MissingSample, Resource::Locked, 0, 0};
    RequireThrows<TextRefused>([&] { f.service.begin({ids, 1}, {}); });
    f.gen.status = {Condition::Pressure, Refusal::None, Resource::PhysicalDdr, 0, 0};
    f.service.begin({ids, 1}, {});
    f.engine.prefill(ids);
    TEST_REQUIRE(f.engine.get_current_context_length() == 2047 && f.gen.heads == 1);
    RequireThrows<std::logic_error>([&] { f.engine.forward(1); });
    f.service.finish();
    ++f.gen.ids.generation;
    RequireThrows<TextRefused>([&] { f.service.begin({{4}, 2}, {}); });
    TEST_REQUIRE(f.engine.get_current_context_length() == 2047);
    --f.gen.ids.generation;
    f.service.begin({{4}, 2}, {});
    f.engine.clear_context();
    f.gen.status = {Condition::Critical, Refusal::Insufficient, Resource::LocalBudget, 1, 0};
    std::vector<int> short_prompt{4};
    RequireThrows<TextRefused>([&] { f.engine.prefill(short_prompt); });
    TEST_REQUIRE(!f.engine.get_current_context_length() && !f.backend.poisoned() && f.gen.heads == 1);
    f.gen.status.reason = Refusal::Transient;
    f.gen.decode = Assessment{Condition::Critical, Refusal::Stale, {}, 0, 0};
    for (int n : {1, 2}) {
        try {
            f.service.begin({short_prompt, n}, {});
            throw std::runtime_error("transient shortage admitted");
        } catch (const TextRefused& e) {
            TEST_REQUIRE(e.assessment.reason == (n == 1 ? Refusal::Transient : Refusal::Stale));
        }
    }
}

void cancellation() {
    Fixture f;
    std::stop_source stop;
    f.gen.stop_after = &stop;
    std::vector<int> ids(35, 17);
    f.service.begin({ids, 1}, stop.get_token());
    RequireThrows<TextCancelled>([&] { f.engine.prefill(ids); });
    TEST_REQUIRE(f.gen.runs == 1 && !f.gen.heads && !f.backend.poisoned());
    TEST_REQUIRE(!f.engine.get_current_context_length());
    f.gen.stop_after = nullptr;
    f.service.begin({ids, 2}, {});
    f.engine.prefill(ids);
    TEST_REQUIRE(f.engine.checkpoint() == 35);
    f.gen.result = Drain::Uncertain;
    RequireThrows<std::runtime_error>([&] { f.engine.forward(1); });
    TEST_REQUIRE(f.backend.poisoned());
    RequireThrows<std::logic_error>([&] { f.engine.clear_context(); });
    RequireThrows<std::logic_error>([&] { f.service.begin({ids, 1}, {}); });
    Fixture bad;
    bad.service.begin({ids, 1}, {});
    bad.gen.bad_row = true;
    RequireThrows<std::domain_error>([&] { bad.engine.prefill(ids); });
    TEST_REQUIRE(bad.backend.poisoned());
}

void independent_stop() {
    Fixture f;
    std::vector<int> ids{4};
    f.service.begin({ids, 2}, {});
    f.engine.prefill(ids);
    f.gen.hard = true;
    RequireThrows<TextRefused>([&] { f.engine.checkpoint(); });
    f.service.abort();
    RequireThrows<TextRefused>([&] { f.service.begin({ids, 2}, {}); });
    TEST_REQUIRE(f.gen.runs == 1 && !f.backend.poisoned());
    Fixture unexpected;
    unexpected.service.begin({ids, 2}, {});
    unexpected.gen.result = Drain::Cancelled;
    RequireThrows<TextRefused>([&] { unexpected.engine.prefill(ids); });
    TEST_REQUIRE(!unexpected.backend.poisoned() && !unexpected.engine.get_current_context_length());
}
} // namespace

int main() {
    RunTest(contract, "real causal_lm ABI, no NPU or foreign state, exact IDs and single-use skip hint");
    RunTest(rounded_row, "causal_lm prefill and forward publish only the RNE-narrowed BF16 text row");
    RunTest(replay, "FLM sampler, first token, live prefix, replay debit and next token vs uninterrupted");
    RunTest(replay_admission, "one-token turns must budget saved decode rows only when replaying them");
    RunTest(between_calls, "abort partial prefill, reject EOS forward and rebuild an identical prompt");
    RunTest(admission, "2047+1, stale identity, missing telemetry and late pressure before submission");
    RunTest(cancellation, "drained stop and clean next turn, uncertain drain and invalid row quarantine");
    RunTest(independent_stop, "independent stop or unrequested drain cannot become client cancellation");
}
