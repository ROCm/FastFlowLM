/// \file benchmark.cpp
/// \brief Scripted timestamps and real journal events. No device or wall clock.
#include "models/qwen4/adaptive/benchmark.hpp"
#include "models/qwen4/adaptive/sequence.hpp"
#include "../phi4_core/test_support.hpp"

#include <array>
#include <vector>

namespace {
using namespace flm::qwen4::adaptive;

constexpr bool commits() {
    TurnMeter m;
    // Accepted output only. Three rejected proposals must never reach the observer.
    const std::array candidates{11, 12, 13, 14, 15};
    m.commit(std::span(candidates).first(2), 600'000'000);
    m.commit(std::array{16, 248044, 17, 18}, 2'600'000'000);
    m.commit(std::array{248046}, 3'000'000'000);
    return m.committed == 5 && m.pad == 1 && m.eos == 1 &&
           m.first_commit_ns == 600'000'000 && m.last_commit_ns == 2'600'000'000;
}
static_assert(commits());

constexpr bool stops() {
    TurnMeter m;
    m.commit(std::array{248044, 248046}, 42);
    return !m.committed && !m.first_commit_ns && !m.last_commit_ns && m.pad == 1 && m.eos == 1;
}
static_assert(stops());

constexpr bool replay_and_tail() {
    TurnMeter m;
    const std::array<int, 10> ids{};
    m.step({Phase::Decode, 4, std::span(ids).first(6), 5, true, false});
    m.step({Phase::Prefill, 2, std::span(ids).first(8), 6, true, false});
    m.step({Phase::Prefill, 3, std::span(ids).first(9), 8, false, false});
    m.step({Phase::Prefill, 3, ids, 9, false, true});
    m.step({Phase::Decode, 4, ids, 9, false, true});
    return m.prefix_credited == 8 && m.prefill_rows == 5 && m.replayed == 3 && m.prefill_tiles == 4;
}
static_assert(replay_and_tail());

constexpr void journal() {
    const TextPlans plans{1, 2, 3, 4, 33};
    TextSequence sequence(plans);
    TurnMeter m;
    auto run = [&](const TextStep& step) {
        m.step(step);
        return Drain::Complete;
    };
    const std::vector<int> input(512, 1);
    sequence.consume(plans, Phase::Prefill, input, false, run);
    sequence.consume(plans, Phase::Prefill, std::array{2}, true, run);
    TEST_REQUIRE(m.prefix_credited == 0 && m.prefill_rows == 513 && m.prefill_tiles == 17);
    TEST_REQUIRE(sequence.checkpoint() == 513);
    sequence.consume(plans, Phase::Decode, std::array{3}, true, run);
    m = {};
    sequence.consume(plans, Phase::Prefill, std::array{4}, true, run);
    TEST_REQUIRE(m.prefix_credited == 514 && !m.replayed && m.prefill_rows == 1);
    TEST_REQUIRE(sequence.restore(plans) == 513);
    m = {};
    sequence.consume(plans, Phase::Prefill, std::array{5}, true, run);
    TEST_REQUIRE(m.prefix_credited == 513 && m.replayed == 513 && m.prefill_rows == 514);
    TEST_REQUIRE(m.prefill_tiles == 18 && !m.committed);
}
static_assert((journal(), true));
} // namespace

int main() {
    RunTest(journal, "adaptive meter: real chunks, live continuation, checkpoint replay and fresh tail");
}
