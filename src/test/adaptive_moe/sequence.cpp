/// \file sequence.cpp
/// \brief Check the exact inputs to the single-sequence executor, without an engine.
#include "models/qwen4/adaptive/sequence.hpp"
#include "models/qwen4/adaptive/iq4_rows.hpp"
#include "prompt_reuse.hpp"
#include "../phi4_core/test_support.hpp"

#include <numeric>

namespace {
using namespace flm::qwen4::adaptive;
constexpr TextPlans plans{71, 101, 102, 103, 32};
constexpr auto prefill = Phase::Prefill, decode = Phase::Decode;
constexpr auto done = [](const TextStep&) { return Drain::Complete; };

void replay() {
    TextSequence seq(plans);
    std::vector<int> ids(69);
    std::iota(ids.begin(), ids.end(), 30);
    ids[31] = 248044; // history cut at a chunk boundary
    ids[64] = 248046; // not a cut
    const auto tokens = std::span{ids};
    size_t calls = 0;
    const auto check = [&](const TextStep& step) {
        // The checkpoint contains two prefill calls and a consumed decode ID,
        // not the additional output sampled from that decode or the old branch.
        constexpr size_t starts[]{0, 32, 33, 34, 66};
        constexpr size_t ends[]{32, 33, 34, 66, 67};
        constexpr uint64_t handles[]{101, 102, 103, 101, 102};
        const size_t i = calls % 5;
        TEST_REQUIRE(step.past == starts[i] && step.tokens.size() == ends[i]);
        TEST_REQUIRE(step.plan == handles[i] && step.phase == (i == 2 ? decode : prefill));
        TEST_REQUIRE(std::ranges::equal(step.tokens, tokens.first(ends[i])));
        TEST_REQUIRE(step.replay == (calls >= 5));
        TEST_REQUIRE(step.logits == (calls == 1 || calls == 2 || calls == 4));
        std::vector<int32_t> positions(step.input().size());
        std::vector<int64_t> slots(positions.size());
        std::vector<uint16_t> mask(positions.size() * attention_capacity);
        prepare_attention(static_cast<int>(step.past), positions, slots, mask);
        TEST_REQUIRE(slots.front() == static_cast<int64_t>(starts[i]));
        for (size_t j = 0; j < positions.size(); ++j) {
            const auto pos = starts[i] + j;
            TEST_REQUIRE(positions[j] == static_cast<int32_t>(pos));
            const auto actual = Iq4Window::ple_for(step.input()[j], step.tokens.first(pos));
            const auto expected = Iq4Window::ple_for(ids[pos], tokens.first(pos));
            for (size_t h = 0; h < 16; ++h)
                TEST_REQUIRE(actual.reads()[actual.indices()[h]].file_offset ==
                             expected.reads()[expected.indices()[h]].file_offset);
        }
        ++calls;
        return Drain::Complete;
    };
    TEST_REQUIRE(seq.restore(plans) == -1);
    TEST_REQUIRE(seq.consume(plans, prefill, tokens.first(33), true, check) == Drain::Complete);
    TEST_REQUIRE(seq.checkpoint() == 33 && seq.history().size() == 33);
    TEST_REQUIRE(seq.consume(plans, decode, tokens.subspan(33, 1), true, check) == Drain::Complete);
    TEST_REQUIRE(!seq.should_restore(ids)); // both match, keep the longer live history
    const std::vector<int> held(seq.history().begin(), seq.history().end());
    const auto skip = plan_prompt_reuse(held, ids).skip;
    TEST_REQUIRE(skip == 34);
    seq.consume(plans, prefill, tokens.subspan(skip, 32), false, check);
    RequireThrows([&] { seq.checkpoint(); }); // between frontend chunks
    seq.consume(plans, prefill, tokens.subspan(66, 1), true, check);
    TEST_REQUIRE(seq.checkpoint() == 67 && calls == 5 && !seq.replayed_tokens());
    TEST_REQUIRE(!seq.should_restore(tokens.first(67))); // identical: must obtain logits
    seq.consume(plans, decode, std::array{900}, true, done);
    TEST_REQUIRE(!seq.should_restore(tokens.first(35))); // previous checkpoint was replaced
    TEST_REQUIRE(seq.should_restore(ids));
    TEST_REQUIRE(seq.restore(plans) == 67 && !seq.replayed_tokens());
    RequireThrows([&] { seq.checkpoint(); });
    const std::vector<int> saved(seq.history().begin(), seq.history().end());
    const auto skipped = plan_prompt_reuse(saved, ids).skip;
    const auto before = seq.replayed_tokens(); // AutoModel takes this AFTER restore()
    TEST_REQUIRE(skipped == 67 && !before);
    seq.consume(plans, prefill, tokens.subspan(skipped), true, [&](const TextStep& step) {
        if (step.replay) return check(step);
        TEST_REQUIRE(calls == 10 && step.past == 67 && step.logits && step.plan == 101);
        TEST_REQUIRE(std::ranges::equal(step.tokens, ids));
        ++calls;
        return Drain::Complete;
    });
    TEST_REQUIRE(calls == 11 && seq.replayed_tokens() - before == skipped);
    TEST_REQUIRE(std::ranges::equal(seq.history(), ids));
    seq.clear();
    TEST_REQUIRE(seq.history().empty() && seq.restore(plans) == -1 && seq.replayed_tokens() == 67);
}

void bounds() {
    auto single = plans;
    single.rows = 1;
    TextSequence seq(single);
    const std::vector<int> full(2048, kTextRows - 1);
    const auto input = std::span{full};
    size_t calls = 0;
    const auto count = [&](const TextStep& step) {
        TEST_REQUIRE(step.past == calls % 2047 && step.input().size() == 1);
        TEST_REQUIRE(step.logits == (calls == 2045 || calls == 2046 || calls == 4093));
        ++calls;
        return Drain::Complete;
    };
    RequireThrows([&] { seq.consume(single, prefill, input, true, count); });
    RequireThrows([&] { seq.consume(single, decode, input.first(1), true, count); });
    seq.consume(single, prefill, input.first(2046), true, count);
    TEST_REQUIRE(seq.checkpoint() == 2046);
    seq.consume(single, decode, input.first(1), true, count);
    RequireThrows([&] { seq.consume(single, decode, input.first(1), true, count); });
    RequireThrows([&] { seq.consume(single, prefill, input.first(1), false, done); });
    TEST_REQUIRE(seq.restore(single) == 2046);
    seq.consume(single, prefill, input.last(1), true, count);
    TEST_REQUIRE(seq.replayed_tokens() == 2046 && calls == 4094);
}

void interrupted_prefill() {
    TextSequence seq(plans);
    // A non-final call needs at least one more prompt row AND the first sample.
    const std::vector<int> long_prompt(2047, 1);
    size_t calls = 0;
    const auto count = [&](const TextStep&) { ++calls; return Drain::Complete; };
    RequireThrows([&] { seq.consume(plans, prefill, long_prompt, false, count); });
    TEST_REQUIRE(!calls);
    seq.consume(plans, prefill, std::array{3}, true, done);
    TEST_REQUIRE(seq.checkpoint() == 1);
    seq.consume(plans, prefill, std::array{4}, false, done);
    RequireThrows([&] { seq.checkpoint(); });
    RequireThrows([&] { seq.should_restore(long_prompt); });
    RequireThrows([&] { seq.consume(plans, decode, std::array{5}, true, count); });
    TEST_REQUIRE(!calls);
    seq.clear(); // cancelled between AutoModel calls, all previous steps drained
    TEST_REQUIRE(seq.restore(plans) == -1 && seq.history().empty());
}

void invalid() {
    TextSequence seq(plans);
    seq.consume(plans, prefill, std::array{99}, true, done);
    TEST_REQUIRE(seq.checkpoint() == 1);
    for (auto bad : {TextPlans{0, 1, 2, 3, 1}, TextPlans{1, 1, 2, 0, 1},
                     TextPlans{1, 3, 3, 4, 1}, TextPlans{1, 2, 3, 2, 1}, TextPlans{1, 2, 3, 3, 1},
                     TextPlans{1, 1, 2, 3, 0}, TextPlans{1, 1, 2, 3, 34}})
        RequireThrows([&] { TextSequence unused(bad); });
    size_t calls = 0;
    const auto count = [&](const TextStep&) { ++calls; return Drain::Complete; };
    for (auto bad : {TextPlans{72, 101, 102, 103, 32}, TextPlans{71, 101, 105, 103, 32},
                     TextPlans{71, 101, 102, 103, 27}}) {
        RequireThrows([&] { seq.restore(bad); });
        RequireThrows([&] { seq.consume(bad, prefill, std::array{0}, true, count); });
    }
    TEST_REQUIRE(seq.restore(plans) == 1);
    RequireThrows([&] { seq.consume(plans, prefill, {}, true, count); });
    RequireThrows([&] { seq.consume(plans, decode, std::array{1, 2}, true, count); });
    RequireThrows([&] { seq.consume(plans, static_cast<Phase>(91), std::array{2}, true, count); });
    for (int bad : {-1, kTextRows, kStoredRows}) {
        std::array<int, 33> ids{};
        ids.back() = bad;
        RequireThrows([&] { seq.consume(plans, prefill, ids, true, count); });
    }
    TEST_REQUIRE(!calls && !seq.replayed_tokens() && seq.history().size() == 1);
    seq.consume(plans, prefill, std::array{0}, true, count);
    TEST_REQUIRE(calls == 2 && seq.replayed_tokens() == 1);
}

void cancelled() {
    for (int stop = 0; stop < 4; ++stop) {
        TextSequence seq(plans);
        const std::array<int, 33> input{};
        seq.consume(plans, prefill, input, true, done);
        TEST_REQUIRE(seq.checkpoint() == 33 && seq.restore(plans) == 33);
        int calls = 0;
        const auto result = seq.consume(plans, prefill, input, true, [&](const TextStep&) {
            RequireThrows([&] { seq.clear(); });
            RequireThrows([&] { seq.consume(plans, decode, std::array{1}, true, done); });
            return calls++ == stop ? Drain::Cancelled : Drain::Complete;
        });
        TEST_REQUIRE(result == Drain::Cancelled && calls == stop + 1 && !seq.poisoned());
        TEST_REQUIRE(seq.replayed_tokens() == (stop == 0 ? 0u : stop == 1 ? 32u : 33u));
        TEST_REQUIRE(seq.history().empty() && seq.restore(plans) == -1);
        RequireThrows([&] { seq.checkpoint(); });
        seq.consume(plans, prefill, std::array{42}, true, [](const TextStep& step) {
            TEST_REQUIRE(!step.past && !step.replay && step.input()[0] == 42);
            return Drain::Complete;
        });
    }
}

void quarantine() {
    for (bool fail : {false, true}) {
        TextSequence seq(plans);
        seq.consume(plans, prefill, std::array{1, 2}, true, done);
        TEST_REQUIRE(seq.checkpoint() == 2 && seq.restore(plans) == 2);
        const auto run = [&] {
            return seq.consume(plans, prefill, std::array{3}, true, [&](const TextStep&) {
                if (fail) throw std::runtime_error("lost completion");
                return Drain::Uncertain;
            });
        };
        if (fail) RequireContains(RequireThrows(run), "lost completion");
        else TEST_REQUIRE(run() == Drain::Uncertain);
        TEST_REQUIRE(seq.poisoned() && !seq.replayed_tokens());
        RequireThrows([&] { seq.clear(); });
        RequireThrows([&] { seq.checkpoint(); });
        RequireThrows([&] { seq.restore(plans); });
        RequireThrows([&] { seq.consume(plans, prefill, std::array{3}, true, done); });
    }
}
} // namespace

int main() {
    RunTest(replay, "live prefix first, single consumed checkpoint, exact phases, positions and replay debit");
    RunTest(bounds, "maximum one-row journal, 2047 + first sample and no extra decode");
    RunTest(interrupted_prefill, "reserve a final prompt row and isolate interruptions between prefill calls");
    RunTest(invalid, "refuse stale generations, changed plans, invalid IDs and shapes before replay");
    RunTest(cancelled, "cancel each replay and fresh chunk, discard partial history, restart from zero");
    RunTest(quarantine, "uncertain drain or exception poisons sequence until teardown");
}
